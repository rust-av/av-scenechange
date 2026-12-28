use std::sync::Arc;

use v_frame::{frame::Frame, pixel::Pixel};

use super::{SceneChangeDetector, ScenecutResult};
use crate::{
    analyze::{
        importance::{
            IMPORTANCE_BLOCK_SIZE, estimate_importance_block_difference, importance_block_sums,
        },
        inter::estimate_inter_costs,
        intra::estimate_intra_costs,
        similarity::estimate_layout_similarity,
    },
    data::motion::FrameMEStats,
    math::Fixed,
};

/// Upper limit for the threshold, in 8-bit luma levels. Highly detailed frames
/// would otherwise need a cost that even an unrelated frame doesn't reach.
const MAX_THRESHOLD: f64 = 140.0;

/// Lower limit for the threshold, in 8-bit luma levels. A flat frame has almost
/// no intra cost, and a brightness change by one level costs 8.
const MIN_THRESHOLD: f64 = 10.0;

/// The threshold rises once less than this share of the brightness layout has
/// changed.
const LAYOUT_CHANGE: f64 = 0.35;

impl<T: Pixel> SceneChangeDetector<T> {
    /// Run a comparison between two frames to determine if they qualify for a
    /// scenecut.
    ///
    /// We gather both intra and inter costs for the frames,
    /// as well as an importance-block-based difference,
    /// and use all three metrics.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(skip_all, fields(input_frameno))
    )]
    pub(super) fn cost_scenecut(
        &mut self,
        frame1: &Arc<Frame<T>>,
        frame2: &Arc<Frame<T>>,
        input_frameno: usize,
    ) -> ScenecutResult {
        let mut intra_cost = 0.0;
        let mut mv_inter_cost = 0.0;
        let mut imp_block_cost = 0.0;
        let mut similarity = 0.0;

        let cols = 2 * self.resolution.0.align_power_of_two_and_shift(3);
        let rows = 2 * self.resolution.1.align_power_of_two_and_shift(3);

        let buffer = if let Some(buffer) = &self.frame_me_stats_buffer {
            Arc::clone(buffer)
        } else {
            let frame_me_stats = FrameMEStats::new_arc_array(cols, rows);
            let clone = Arc::clone(&frame_me_stats);
            self.frame_me_stats_buffer = Some(frame_me_stats);
            clone
        };

        rayon::scope(|s| {
            s.spawn(|_| {
                let temp_plane = self
                    .temp_plane
                    .get_or_insert_with(|| frame2.y_plane.clone());

                let intra_costs = estimate_intra_costs(temp_plane, frame2, self.bit_depth);
                if let Some(ref mut intra_cache) = self.intra_costs {
                    intra_cache.insert(input_frameno, intra_costs.clone());
                }

                intra_cost = intra_costs.iter().map(|&cost| cost as u64).sum::<u64>() as f64
                    / intra_costs.len() as f64;
            });
            s.spawn(|_| {
                mv_inter_cost = estimate_inter_costs(
                    frame2,
                    frame1,
                    self.bit_depth,
                    self.frame_rate,
                    self.chroma_sampling,
                    buffer,
                );
            });
            s.spawn(|_| {
                if self.block_sums.is_empty() {
                    self.block_sums = importance_block_sums(frame1);
                }
                let sums = importance_block_sums(frame2);
                imp_block_cost = estimate_importance_block_difference(&sums, &self.block_sums);
                similarity = estimate_layout_similarity(
                    &sums,
                    &self.block_sums,
                    &mut self.brightness_history,
                    self.resolution.0 / IMPORTANCE_BLOCK_SIZE,
                    self.bit_depth,
                );
                self.block_sums = sums;
            });
        });

        let scale = f64::from(1u32 << (self.bit_depth - 8));
        let threshold = intra_cost.clamp(MIN_THRESHOLD * scale, MAX_THRESHOLD * scale)
            * (LAYOUT_CHANGE / (1.0 - similarity).max(1e-3)).max(1.0);

        ScenecutResult {
            inter_cost: mv_inter_cost,
            imp_block_cost,
            threshold,
            backward_adjusted_cost: 0.0,
            forward_adjusted_cost: 0.0,
        }
    }
}
