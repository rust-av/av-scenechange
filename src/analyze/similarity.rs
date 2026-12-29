#[cfg(test)]
mod tests;

use std::mem;

use v_frame::{pixel::Pixel, plane::Plane};

use super::importance::IMPORTANCE_BLOCK_SIZE;
use crate::data::{pixel_as_u32, plane::AsRegion};

const GRID_COLS: usize = 64;
const GRID_ROWS: usize = 36;

/// Smallest standard deviation product, in 8-bit luma levels, that counts as
/// structure rather than noise in a flat frame.
const MIN_DEVIATION: f64 = 2.0;

/// Black in both frames up to this level, in 8-bit luma levels. Limited range
/// video has black at 16.
const BLACK: f64 = 17.0;

/// Allow slightly raised black levels only in shared letterbox rows.
const LETTERBOX_BLACK: f64 = 20.0;
/// Keep visible row detail even when every cell is below `LETTERBOX_BLACK`.
const LETTERBOX_SPREAD: f64 = 1.0;

/// Largest deviation from an exact mix of its neighbors for a blended frame.
const MAX_BLEND_ERROR: f64 = 0.25;

/// Correlation of the overall brightness layout with the previous frame, from
/// 1.0 for the same picture to 0.0 or less for an unrelated one. Stays high
/// during motion.
#[cfg_attr(feature = "tracing", tracing::instrument(skip_all))]
pub(super) fn estimate_layout_similarity(
    sums: &[i64],
    ref_sums: &[i64],
    history: &mut [Vec<f64>; 2],
    block_cols: usize,
    bit_depth: usize,
) -> f64 {
    let cur = brightness_grid(sums, block_cols, bit_depth);
    let [last, earlier] = history;
    if last.is_empty() {
        *last = brightness_grid(ref_sums, block_cols, bit_depth);
    }
    let prev = if is_blend(last, earlier, &cur) {
        &*earlier
    } else {
        &*last
    };

    let similarity = correlation(&cur, prev, block_cols.min(GRID_COLS));

    mem::swap(last, earlier);
    *last = cur;

    similarity
}

/// Whether a short shift leaves nearly identical pixels in the overlap.
pub(super) fn is_small_translation<T: Pixel>(
    before: &Plane<T>,
    after: &Plane<T>,
    bit_depth: usize,
) -> bool {
    // ponytail: Use a bounded full-pixel check for startup candidates. Wider
    // or subpixel searches would need a dedicated motion estimator.
    const MAX_SHIFT: isize = 16;
    let width = before.width();
    let height = before.height();
    if width != after.width()
        || height != after.height()
        || width.min(height) < 2 * MAX_SHIFT as usize
    {
        return false;
    }

    let (before, after) = (before.as_region(), after.as_region());
    let tolerance = 1 << (bit_depth - 8);
    (-MAX_SHIFT..=MAX_SHIFT).any(|dy| {
        let (before_y, after_y) = (dy.max(0) as usize, (-dy).max(0) as usize);
        (-MAX_SHIFT..=MAX_SHIFT).any(|dx| {
            let (before_x, after_x) = (dx.max(0) as usize, (-dx).max(0) as usize);
            let agrees = |step| {
                (0..height - dy.unsigned_abs()).step_by(step).all(|y| {
                    let a = &before[y + before_y][before_x..];
                    let b = &after[y + after_y][after_x..];
                    a.iter()
                        .zip(b)
                        .take(width - dx.unsigned_abs())
                        .step_by(step)
                        .all(|(&a, &b)| pixel_as_u32(a).abs_diff(pixel_as_u32(b)) <= tolerance)
                })
            };
            // Reject most shifts with sparse samples before checking every pixel.
            (dx != 0 || dy != 0) && agrees(17) && agrees(1)
        })
    })
}

/// Whether `grid` is a mix of the frames around it. Deinterlacing and frame rate
/// conversion leave such a frame at a cut, and it resembles both scenes.
fn is_blend(grid: &[f64], before: &[f64], after: &[f64]) -> bool {
    if before.len() != grid.len() {
        return false;
    }
    let change = || before.iter().zip(after).map(|(b, a)| a - b);
    let step = || before.iter().zip(grid).map(|(b, g)| g - b);
    let energy = change().map(|c| c * c).sum::<f64>();
    let share = change().zip(step()).map(|(c, s)| c * s).sum::<f64>() / energy;
    let error = change()
        .zip(step())
        .map(|(c, s)| share.mul_add(-c, s).powi(2))
        .sum::<f64>();
    (0.2..=0.8).contains(&share) && error <= MAX_BLEND_ERROR.powi(2) * energy
}

/// Mean luma on a coarse grid, in 8-bit levels. The fixed grid size keeps the
/// result independent of the resolution.
fn brightness_grid(sums: &[i64], block_cols: usize, bit_depth: usize) -> Vec<f64> {
    let block_rows = sums.len() / block_cols.max(1);
    let cols = block_cols.min(GRID_COLS);
    let rows = block_rows.min(GRID_ROWS);

    let grid_cols: Vec<_> = (0..block_cols).map(|x| x * cols / block_cols).collect();
    let mut cells = vec![(0, 0); cols * rows];
    for (y, row) in sums.chunks_exact(block_cols.max(1)).enumerate() {
        let cells = &mut cells[y * rows / block_rows * cols..][..cols];
        for (sum, &x) in row.iter().zip(&grid_cols) {
            cells[x].0 += sum;
            cells[x].1 += 1;
        }
    }

    let scale = ((IMPORTANCE_BLOCK_SIZE * IMPORTANCE_BLOCK_SIZE) << (bit_depth - 8)) as f64;
    cells
        .into_iter()
        .map(|(sum, blocks)| sum as f64 / (f64::from(blocks) * scale))
        .collect()
}

fn is_letterbox_row(row: &[f64]) -> bool {
    let mut min = LETTERBOX_BLACK;
    let mut max = 0.0_f64;
    row.iter().all(|&luma| {
        min = min.min(luma);
        max = max.max(luma);
        max <= LETTERBOX_BLACK && max - min <= LETTERBOX_SPREAD
    })
}

/// Pearson correlation after excluding shared black cells and near-black
/// letterbox rows, or 0.0 if one side has no structure to compare.
fn correlation(a: &[f64], b: &[f64], cols: usize) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }

    let mut picture_rows = a
        .chunks_exact(cols)
        .zip(b.chunks_exact(cols))
        .enumerate()
        .filter(|&(_, (a, b))| !is_letterbox_row(a) || !is_letterbox_row(b));
    let (a, b) = if let Some((first, _)) = picture_rows.next() {
        let last = picture_rows.next_back().map_or(first, |(row, _)| row);
        let picture = first * cols..(last + 1) * cols;
        (&a[picture.clone()], &b[picture])
    } else {
        // Keep the whole grid when a dark picture has no distinct borders.
        (a, b)
    };

    let (a, b): (Vec<_>, Vec<_>) = a.iter().zip(b).filter(|(a, b)| a.max(**b) > BLACK).unzip();
    let count = a.len().max(1) as f64;
    let mean = |cells: &[f64]| cells.iter().sum::<f64>() / count;
    let covariance = |a: &[f64], b: &[f64]| {
        let products = a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        mean(a).mul_add(-mean(b), products / count)
    };

    let deviation = (covariance(&a, &a) * covariance(&b, &b)).sqrt();
    if deviation >= MIN_DEVIATION {
        covariance(&a, &b) / deviation
    } else {
        0.0
    }
}
