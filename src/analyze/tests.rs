#![allow(clippy::unwrap_used, reason = "allow in test files")]

use std::sync::Arc;

use num_rational::Rational32;
use v_frame::{
    chroma::ChromaSubsampling,
    frame::{Frame, FrameBuilder},
};

use super::*;

const LOOKAHEAD: usize = 5;

fn flat_frame(value: u8) -> Arc<Frame<u8>> {
    let mut frame = FrameBuilder::new(64, 64, ChromaSubsampling::Yuv420, 8)
        .luma_padding_left(64)
        .luma_padding_right(64)
        .luma_padding_top(64)
        .luma_padding_bottom(64)
        .build::<u8>()
        .unwrap();
    frame.y_plane.data_mut().fill(value);
    for plane in [&mut frame.u_plane, &mut frame.v_plane]
        .into_iter()
        .flatten()
    {
        plane.data_mut().fill(128);
    }
    Arc::new(frame)
}

/// Runs the detector over flat frames of the given luma values, feeding it
/// the same frame sets as `detect_scene_changes`, and returns the keyframes.
fn keyframes(mode: SceneDetectionSpeed, values: &[u8]) -> Vec<usize> {
    let frames: Vec<_> = values.iter().map(|&v| flat_frame(v)).collect();
    let mut detector = SceneChangeDetector::<u8>::new(
        (64, 64),
        8,
        Rational32::new(30, 1),
        ChromaSubsampling::Yuv420,
        LOOKAHEAD,
        mode,
        0,
        240,
    );
    let mut keyframes = vec![0];
    for frameno in 1..frames.len() {
        let end = (frameno + LOOKAHEAD + 1).min(frames.len());
        let frame_set: Vec<_> = frames[frameno - 1..end].iter().collect();
        if frame_set.len() < 2 {
            break;
        }
        let previous_keyframe = *keyframes.last().unwrap();
        if detector
            .analyze_next_frame(&frame_set, frameno, previous_keyframe)
            .0
        {
            keyframes.push(frameno);
        }
    }
    keyframes
}

/// Two black frames, then `len` white frames, then black again.
fn white_segment(len: usize) -> Vec<u8> {
    let mut values = vec![0, 0];
    values.extend(std::iter::repeat_n(255, len));
    values.extend(std::iter::repeat_n(0, 12));
    values
}

#[test]
fn standard_cut_before_segment_longer_than_flash() {
    // The segment ends exactly `LOOKAHEAD` frames after it starts, so it is
    // longer than the maximum flash length and starts a new scene.
    let kf = keyframes(SceneDetectionSpeed::Standard, &white_segment(LOOKAHEAD));
    assert!(kf.contains(&2), "keyframes: {kf:?}");
}

#[test]
fn standard_no_cut_before_flash() {
    let kf = keyframes(SceneDetectionSpeed::Standard, &white_segment(LOOKAHEAD - 1));
    assert!(!kf.contains(&2), "keyframes: {kf:?}");
}

#[test]
fn standard_cut_before_long_segment() {
    let kf = keyframes(SceneDetectionSpeed::Standard, &white_segment(LOOKAHEAD + 1));
    assert!(kf.contains(&2), "keyframes: {kf:?}");
}
