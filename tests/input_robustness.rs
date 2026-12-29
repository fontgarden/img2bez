// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Unusual and invalid inputs return a result. They do not panic.

use img2bez::kurbo::Shape;
use img2bez::{TraceError, TraceOptions, trace_gray, trace_sdf};

/// A white canvas with anti-aliased black disks `(cx, cy, radius)`.
fn disks(width: u32, height: u32, disks: &[(f64, f64, f64)]) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
            let coverage = disks
                .iter()
                .map(|&(cx, cy, r)| {
                    (r - ((px - cx).powi(2) + (py - cy).powi(2)).sqrt() + 0.5)
                        .clamp(0.0, 1.0)
                })
                .fold(0.0, f64::max);
            pixels.push((255.0 * (1.0 - coverage)).round() as u8);
        }
    }
    pixels
}

#[test]
fn speck_beside_a_disk_traces() {
    // The speck used to produce a section with a zero chord, and the
    // handle clamp panicked on it.
    let pixels = disks(500, 500, &[(250.0, 250.0, 150.0), (60.3, 70.4, 2.8)]);
    let outline = trace_gray(500, 500, pixels, &TraceOptions::default())
        .expect("the disk traces");
    assert!(!outline.contours.is_empty());
}

#[test]
fn empty_image_has_no_contours() {
    let result = trace_gray(0, 0, Vec::new(), &TraceOptions::default());
    assert!(matches!(result, Err(TraceError::NoContours)));
}

#[test]
fn options_out_of_range_are_rejected() {
    let cases: [fn(&mut TraceOptions); 6] = [
        |o| o.smoothing = f64::NAN,
        |o| o.em_height = f64::NAN,
        |o| o.em_height = f64::INFINITY,
        |o| o.em_height = 0.0,
        |o| o.pre_blur = f64::INFINITY,
        |o| o.fit_accuracy = -1.0,
    ];
    for set in cases {
        let mut opts = TraceOptions::default();
        set(&mut opts);
        let pixels = disks(120, 120, &[(60.0, 60.0, 40.0)]);
        let result = trace_gray(120, 120, pixels, &opts);
        assert!(
            matches!(result, Err(TraceError::InvalidInput(_))),
            "expected InvalidInput, got {result:?}"
        );
    }
}

#[test]
fn signed_field_dimensions_are_checked() {
    let opts = TraceOptions::default();
    let short = trace_sdf(8, 8, &[1.0; 10], 4, &opts);
    assert!(matches!(short, Err(TraceError::InvalidInput(_))));

    let field = vec![1.0; 64];
    let too_large = trace_sdf(8, 8, &field, 100_000_000, &opts);
    assert!(matches!(too_large, Err(TraceError::InvalidInput(_))));

    let empty = trace_sdf(0, 0, &[], 4, &opts);
    assert!(matches!(empty, Err(TraceError::NoContours)));
}

#[test]
fn small_dots_keep_their_size() {
    // Adaptive smoothing used to escalate on every contour under about
    // 63 samples and shrink it: a 16 px dot traced 4.6 px wide.
    let scale = 1088.0 / 500.0;
    for diameter in [10.0, 12.0, 16.0, 19.0, 24.0] {
        let radius = diameter / 2.0;
        let pixels =
            disks(500, 500, &[(250.0, 300.0, 120.0), (250.0, 90.0, radius)]);
        let mut opts = TraceOptions::default();
        opts.grid = 0;
        let outline = trace_gray(500, 500, pixels, &opts).unwrap();
        let dot = outline
            .to_bezpaths()
            .iter()
            .map(|p| p.bounding_box())
            .min_by(|a, b| a.area().total_cmp(&b.area()))
            .unwrap();
        let expected = diameter * scale;
        for size in [dot.width(), dot.height()] {
            assert!(
                (size - expected).abs() < 0.12 * expected,
                "{diameter} px dot traced {size:.1} units, \
                 expected {expected:.1}"
            );
        }
    }
}

#[test]
fn glyph_cropped_flush_to_the_image_traces() {
    // An H that touches all four image borders has half of its outline on
    // the border. The frame filter used to discard it as a scan frame.
    let (width, height) = (300u32, 400u32);
    let pixels: Vec<u8> = (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                let stem = !(60..240).contains(&x);
                let bar = (170..230).contains(&y);
                if stem || bar { 0 } else { 255 }
            })
        })
        .collect();
    let outline =
        trace_gray(width, height, pixels, &TraceOptions::default()).unwrap();
    assert_eq!(outline.contours.len(), 1);
}

#[test]
fn photo_profile_keeps_straight_edges_as_lines() {
    // The photo profile lifts lines to cubics for its merge pass. It used
    // to emit the unmerged ones as curves: a rectangle had no lines.
    let (width, height) = (400u32, 400u32);
    let pixels: Vec<u8> = (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                let ink = (100..300).contains(&x) && (80..320).contains(&y);
                if ink { 0 } else { 255 }
            })
        })
        .collect();
    let opts = TraceOptions::for_profile(img2bez::Profile::Photo);
    let outline = trace_gray(width, height, pixels, &opts).unwrap();
    // The photo pre-blur rounds the four corners of the raster; whether
    // they come back sharp is not what this test checks. The four sides
    // must be lines.
    let points = &outline.contours[0].points;
    assert_eq!(
        points
            .iter()
            .filter(|p| p.kind == img2bez::PointKind::Line)
            .count(),
        4,
        "expected four straight sides, got {points:?}"
    );
}

#[test]
fn small_glyph_on_a_large_canvas_keeps_its_resolution() {
    // The uniform background of a large canvas used to make the image
    // read as a nearest-neighbor upscale. The tracer halved it four times
    // and the 60 px disk traced 55 px tall.
    let pixels = disks(2000, 2000, &[(1000.0, 1000.0, 30.0)]);
    let mut opts = TraceOptions::default();
    opts.grid = 0;
    let outline = trace_gray(2000, 2000, pixels, &opts).unwrap();
    let bounds = outline.bounds().unwrap();
    let expected = 60.0 * 1088.0 / 2000.0;
    for size in [bounds.width(), bounds.height()] {
        assert!(
            (size - expected).abs() < 0.03 * expected,
            "traced {size:.2} units, expected {expected:.2}"
        );
    }
}

#[test]
fn smooth_g2_produces_parsimonious_smooth_curves() {
    use img2bez::{PointKind, TraceMode};

    // Long straight edges exercise the cleanup pass that converts
    // nearly straight cubics to lines. The hole exercises both windings.
    let pixels = (0..96)
        .flat_map(|y| {
            (0..96).map(move |x| {
                let outer = (8..88).contains(&x) && (12..84).contains(&y);
                let inner = (28..68).contains(&x) && (32..64).contains(&y);
                if outer && !inner { 0 } else { 255 }
            })
        })
        .collect::<Vec<_>>();
    let mut options = TraceOptions::default();
    options.mode = TraceMode::SmoothG2;
    let outline = trace_gray(96, 96, pixels, &options).unwrap();
    assert_eq!(outline.contours.len(), 2);
    for contour in &outline.contours {
        let on_curve = contour
            .points
            .iter()
            .filter(|p| p.kind != PointKind::OffCurve)
            .count();
        // Parsimonious structural knots (not hundreds of uniform spline beads).
        assert!(
            on_curve <= 16,
            "expected parsimonious SmoothG2 contour, got {on_curve} on-curve points"
        );
        for point in &contour.points {
            assert!(
                point.kind == PointKind::OffCurve
                    || (matches!(
                        point.kind,
                        PointKind::Curve | PointKind::Line
                    ) && point.smooth)
            );
        }
    }
}
