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

fn detector(lookahead_distance: usize) -> SceneChangeDetector<u8> {
    SceneChangeDetector::new(
        (1024, 576),
        8,
        Rational32::new(24, 1),
        ChromaSubsampling::Monochrome,
        lookahead_distance,
        SceneDetectionSpeed::Standard,
        1,
        usize::MAX,
    )
}

fn detect_cuts(frames: usize, luma: impl Fn(usize, usize, usize) -> usize) -> Vec<usize> {
    detect_cuts_with(detector(5), frames, luma)
}

fn detect_cuts_with(
    mut detector: SceneChangeDetector<u8>,
    frames: usize,
    luma: impl Fn(usize, usize, usize) -> usize,
) -> Vec<usize> {
    let frames: Vec<_> = (0..frames)
        .map(|n| Arc::new(frame::<u8>(1024, 576, 8, |x, y| luma(n, x, y))))
        .collect();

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
fn ignores_the_end_of_a_pan_without_flash_detection() {
    let cuts = detect_cuts_with(detector(0), 30, |n, x, y| scene(1)(x + n.min(15), y));
    assert_eq!(cuts, [0]);
}

#[test]
fn ignores_the_end_of_a_short_pan_at_the_start() {
    let cuts = detect_cuts(30, |n, x, y| scene(1)(x + n.min(3), y));
    assert_eq!(cuts, [0]);
}

#[test]
fn detects_an_early_cut_after_one_motion_sample() {
    let cuts = detect_cuts(24, |n, x, y| match n {
        0..=1 => scene(1)(x, y),
        2 => scene(1)(x + 1, y),
        _ => scene(2)(x, y),
    });
    assert_eq!(cuts, [0, 3]);
}

#[test]
fn ignores_the_end_of_a_short_pan_after_a_pause() {
    let cuts = detect_cuts(24, |n, x, y| {
        let offset = n.saturating_sub(1).min(2);
        scene(1)(x + offset, y)
    });
    assert_eq!(cuts, [0]);
}

#[test]
fn detects_early_cuts_without_flash_detection() {
    for cut in 1..=8 {
        let cuts = detect_cuts_with(
            detector(0),
            20,
            |n, x, y| {
                if n < cut { 16 } else { scene(1)(x, y) }
            },
        );
        assert_eq!(cuts, [0, cut]);
    }
}

#[test]
fn detects_a_cut_to_near_black_with_flicker() {
    let cuts = detect_cuts(30, |n, x, y| match n {
        0..15 => scene(1)(x, y),
        15..17 => 17,
        _ => 16,
    });
    assert_eq!(cuts, [0, 15]);
}

#[test]
fn detects_a_cut_between_black_bars() {
    for bar_luma in [16, 18, 20] {
        let cuts = detect_cuts(30, |n, x, y| {
            if (5..31).contains(&y) {
                60 + scene((n / 15) as u32)(x, y) / 2
            } else {
                bar_luma
            }
        });
        assert_eq!(cuts, [0, 15], "bar luma {bar_luma}");
    }
}

#[test]
fn dark_edge_texture_preserves_layout_through_a_light_change() {
    let cuts = detect_cuts(30, |n, x, y| {
        if (5..31).contains(&y) {
            if n < 15 { 40 } else { 52 }
        } else if x.is_multiple_of(2) {
            16
        } else if n < 15 {
            18
        } else {
            19
        }
    });
    assert_eq!(cuts, [0]);
}

#[test]
fn detects_a_cut_between_nearly_flat_frames() {
    let cuts = detect_cuts(30, |n, _, y| if n < 15 { 16 } else { 30 } + y / 4 % 2);
    assert_eq!(cuts, [0, 15]);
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
    let mut detector = detector(5);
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

#[test]
fn detects_both_cuts_at_the_flash_boundary() {
    let cuts = detect_cuts(19, |n, _, _| if (2..7).contains(&n) { 255 } else { 0 });
    assert_eq!(cuts, [0, 2, 7]);
}

#[test]
fn ignores_the_start_of_a_short_flash() {
    let cuts = detect_cuts(18, |n, _, _| if (2..6).contains(&n) { 255 } else { 0 });
    assert!(!cuts.contains(&2), "cuts: {cuts:?}");
}

#[test]
fn detects_a_cut_before_a_longer_segment() {
    let cuts = detect_cuts(20, |n, _, _| if (2..8).contains(&n) { 255 } else { 0 });
    assert!(cuts.contains(&2), "cuts: {cuts:?}");
}

#[test]
fn detects_hard_cuts_with_one_frame_lookahead() {
    use std::io::Cursor;

    use av_decoders::DecoderImpl;

    use crate::{Decoder, DetectionOptions, detect_scene_changes};

    // Exercise the public API so the detector sees the actual one-frame
    // lookahead window, including the shorter window at end of input.
    let mut clip = b"YUV4MPEG2 W64 H64 F30:1 Ip C420jpeg\n".to_vec();
    for n in 0..36 {
        clip.extend_from_slice(b"FRAME\n");
        let luma = if (12..24).contains(&n) { 255 } else { 0 };
        clip.extend_from_slice(&[luma; 64 * 64]);
        clip.extend_from_slice(&[128; 2 * 32 * 32]);
    }
    let input = y4m::decode(Box::new(Cursor::new(clip)) as Box<dyn std::io::Read>).unwrap();
    let mut decoder = Decoder::from_decoder_impl(DecoderImpl::Y4m(input)).unwrap();
    let opts = DetectionOptions {
        lookahead_distance: 1,
        ..DetectionOptions::default()
    };
    let result = detect_scene_changes::<u8>(&mut decoder, opts, None, None, None).unwrap();
    assert_eq!(result.frame_count, 36);
    assert_eq!(result.scene_changes, [0, 12, 24]);
}
