use super::*;
use crate::analyze::{
    importance::importance_block_sums,
    tests::{frame, scene},
};
use v_frame::{frame::Frame, pixel::Pixel};

fn similarity<T: Pixel>(frame: &Frame<T>, ref_frame: &Frame<T>, bit_depth: usize) -> f64 {
    estimate_layout_similarity(
        &importance_block_sums(frame),
        &importance_block_sums(ref_frame),
        &mut Default::default(),
        frame.y_plane.width() / IMPORTANCE_BLOCK_SIZE,
        bit_depth,
    )
}

#[test]
fn unrelated_frames_are_not_similar() {
    let result = similarity(
        &frame::<u8>(1024, 576, 8, scene(1)),
        &frame::<u8>(1024, 576, 8, scene(2)),
        8,
    );
    assert!(result < 0.3, "{result}");
}

#[test]
fn layout_survives_a_lighting_change() {
    let lit = |x, y| scene(1)(x, y) + x / 2;
    let unlit = |x, y| scene(1)(x, y) / 2;
    let result = similarity(
        &frame::<u8>(1024, 576, 8, unlit),
        &frame::<u8>(1024, 576, 8, lit),
        8,
    );
    assert!(result > 0.9, "{result}");
}

#[test]
fn flat_frames_are_not_similar() {
    let result = similarity(
        &frame::<u8>(1024, 576, 8, |_, _| 16),
        &frame::<u8>(1024, 576, 8, |_, _| 235),
        8,
    );
    assert_eq!(result, 0.0);
}

#[test]
fn similarity_is_independent_of_resolution_and_bit_depth() {
    let dimmed = |x, y| scene(1)(x, y) * 3 / 4;
    let small = similarity(
        &frame::<u8>(1024, 576, 8, dimmed),
        &frame::<u8>(1024, 576, 8, scene(1)),
        8,
    );
    let large = similarity(
        &frame::<u16>(2048, 1152, 10, dimmed),
        &frame::<u16>(2048, 1152, 10, scene(1)),
        10,
    );
    assert!((small - large).abs() < 1e-6);
}

#[test]
fn frames_smaller_than_a_block_are_supported() {
    let tiny = frame::<u8>(4, 4, 8, |_, _| 100);
    let result = similarity(&tiny, &tiny, 8);
    assert_eq!(result, 0.0);
}
