// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Per-call learned head settings and legacy process defaults.

use img2bez::{
    Outline, TraceOptions, set_corner_head, set_site_head, trace_gray,
};

// A six-lobed contour gives the gates turns of several concentrations.
fn traced(corner: Option<bool>, site: Option<bool>) -> Outline {
    let size = 128;
    let pixels = (0..size)
        .flat_map(|y| {
            (0..size).map(move |x| {
                let dx = f64::from(x) - 64.0;
                let dy = f64::from(y) - 64.0;
                let radius = 38.0 + 12.0 * (6.0 * dy.atan2(dx)).cos();
                ((dx.hypot(dy) - radius + 0.5).clamp(0.0, 1.0) * 255.0) as u8
            })
        })
        .collect();
    let mut opts = TraceOptions::default();
    opts.corner_head = corner;
    opts.site_head = site;
    trace_gray(size, size, pixels, &opts).unwrap()
}

#[test]
fn per_trace_heads_override_legacy_defaults() {
    let heuristic = traced(Some(false), Some(false));
    let corner = traced(Some(true), Some(false));
    let site = traced(Some(false), Some(true));
    assert_ne!(heuristic, site, "fixture must exercise site decisions");
    assert_ne!(heuristic, corner, "fixture must exercise corner decisions");

    set_corner_head(Some(true));
    assert_eq!(traced(None, None), corner);
    set_site_head(Some(true));
    assert_eq!(traced(None, None), site);
    std::thread::scope(|scope| {
        let disabled = scope.spawn(|| traced(Some(false), Some(false)));
        let corner_only = scope.spawn(|| traced(None, Some(false)));
        assert_eq!(disabled.join().unwrap(), heuristic);
        assert_eq!(corner_only.join().unwrap(), corner);
    });
    set_site_head(None);
    set_corner_head(None);
    assert_eq!(traced(None, None), heuristic);
}
