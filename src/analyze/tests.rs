#![allow(clippy::unwrap_used, reason = "allow in test files")]

use v_frame::frame::FrameBuilder;

use super::*;
use crate::data::pixel_from_u16;

pub(super) fn frame<T: Pixel>(
    width: usize,
    height: usize,
    bit_depth: usize,
    luma: impl Fn(usize, usize) -> usize,
) -> Frame<T> {
    let mut frame = FrameBuilder::new(
        width,
        height,
        ChromaSubsampling::Monochrome,
        bit_depth as u8,
    )
    .build::<T>()
    .unwrap();
    let stride = frame.y_plane.geometry().stride();
    let origin = frame.y_plane.geometry().data_origin();
    let data = frame.y_plane.data_mut();
    for y in 0..height {
        for x in 0..width {
            data[origin + y * stride + x] =
                pixel_from_u16((luma(x * 64 / width, y * 36 / height) << (bit_depth - 8)) as u16);
        }
    }
    frame
}

pub(super) fn scene(seed: u32) -> impl Fn(usize, usize) -> usize {
    move |x, y| {
        let mut hash = (x as u32 | ((y as u32) << 8) | (seed << 16)).wrapping_mul(0x9E37_79B1);
        hash = (hash ^ (hash >> 15)).wrapping_mul(0x85EB_CA77);
        60 + ((hash ^ (hash >> 13)) % 120) as usize
    }
}

fn detector() -> SceneChangeDetector<u8> {
    SceneChangeDetector::new(
        (1024, 576),
        8,
        Rational32::new(24, 1),
        ChromaSubsampling::Monochrome,
        5,
        SceneDetectionSpeed::Standard,
        1,
        usize::MAX,
    )
}

fn detect_cuts(frames: usize, luma: impl Fn(usize, usize, usize) -> usize) -> Vec<usize> {
    let frames: Vec<_> = (0..frames)
        .map(|n| Arc::new(frame::<u8>(1024, 576, 8, |x, y| luma(n, x, y))))
        .collect();
    let mut detector = detector();

    let mut cuts = vec![0];
    for n in 1..frames.len() {
        let window: Vec<_> = frames[n - 1..].iter().take(7).collect();
        if detector
            .analyze_next_frame(&window, n, *cuts.last().unwrap())
            .0
        {
            cuts.push(n);
        }
    }
    cuts
}

#[test]
fn detects_a_cut_between_dark_scenes() {
    let cuts = detect_cuts(30, |n, x, y| 16 + scene((n / 15) as u32)(x, y) / 5);
    assert_eq!(cuts, [0, 15]);
}

#[test]
fn ignores_lights_going_out() {
    let cuts = detect_cuts(30, |n, x, y| scene(1)(x, y) / (1 + n / 15));
    assert_eq!(cuts, [0]);
}

#[test]
fn ignores_the_end_of_a_pan() {
    let cuts = detect_cuts(30, |n, x, y| scene(1)(x + n.min(15), y));
    assert_eq!(cuts, [0]);
}

#[test]
fn detects_a_cut_with_a_blended_frame() {
    let cuts = detect_cuts(30, |n, x, y| {
        let (old, new) = (scene(1)(x, y), scene(2)(x, y));
        match n {
            0..15 => old,
            15 => old.midpoint(new),
            _ => new,
        }
    });
    assert_eq!(cuts, [0, 16]);
}

#[test]
fn detects_a_cut_from_motion_to_a_calm_scene() {
    let score = |inter_cost, imp_block_cost, forward_adjusted_cost| ScenecutResult {
        inter_cost,
        imp_block_cost,
        backward_adjusted_cost: 0.0,
        forward_adjusted_cost,
        threshold: 140.0,
    };
    let mut detector = detector();
    detector.score_deque = [
        vec![score(500.0, 8.0, 0.0); 5],
        vec![score(1100.0, 70.0, 600.0)],
        vec![score(1000.0, 20.0, 0.0); 5],
    ]
    .concat();
    assert!(detector.adaptive_scenecut().0);

    detector.score_deque[5].imp_block_cost = 20.0;
    assert!(!detector.adaptive_scenecut().0);
}
