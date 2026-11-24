// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Post-processing pipeline for traced bezier contours: light structural
//! passes after the fitter's heavy shaping. See [`process`] for the order.

mod chamfer;
mod direction;
mod even;
mod fidelity;
mod inflection;
mod simplify;
mod snap;
mod straighten;

use kurbo::BezPath;

use crate::model::config::TraceOptions;
use crate::pipeline::vectorize::oracle::ContourLedger;

/// Max angle (degrees) from exact H/V before a handle is snapped; catches
/// residual off-axis handles introduced by grid snapping.
const HV_HANDLE_SNAP_THRESHOLD_DEG: f64 = 15.0;

/// Photo-profile fairing tolerance (font units): features whose merge
/// deviates less than this are soft-scan edge noise and fair out; more is
/// real structure. Clean/wild keep all features (KEEP_ALL_EXTREMA).
const PHOTO_FAIR_DEV: f64 = 3.0;

/// Apply post-processing steps to traced contours.
///
/// In order: fix direction → straighten runs → simplify (merge redundant
/// points; deviation-fair on the photo profile) → grid snap → H/V handle
/// snap → inflection anchoring → chamfer → handle evening → handle cap →
/// integer handle rounding.
pub fn process(paths: &[BezPath], config: &TraceOptions) -> Vec<BezPath> {
    process_recorded(paths, config, None)
}

/// [`process`] that also records the source deviation of every contour
/// after every pass in `ledgers` (one per path, same order). The ledgers
/// only read the paths; the result is the same with and without them.
pub(crate) fn process_recorded(
    paths: &[BezPath],
    config: &TraceOptions,
    mut ledgers: Option<&mut [ContourLedger]>,
) -> Vec<BezPath> {
    let mut note = |pass: &'static str, result: &[BezPath]| {
        if let Some(ledgers) = ledgers.as_deref_mut() {
            for (l, p) in ledgers.iter_mut().zip(result) {
                l.record_path(pass, p, true);
            }
        }
    };
    let mut result = paths.to_vec();

    if config.fix_direction {
        result = direction::fix_directions(&result);
        note("fix_directions", &result);
    }

    // Faithful mode: the contour is the truth; no design cleanup.
    if config.faithful {
        return result;
    }

    let reference = result.clone();
    let constrain = |previous: &[BezPath], candidate| {
        fidelity::constrain(
            &reference,
            previous,
            candidate,
            config.cleanup_max_deviation,
        )
    };
    result = constrain(
        &result,
        result
            .iter()
            .map(straighten::flatten_straight_runs)
            .collect(),
    );
    note("flatten_straight_runs", &result);

    let fair_dev = if config.profile == crate::model::config::Profile::Photo {
        // IMG2BEZ_PHOTO_FAIR_DEV overrides the default for offline tuning
        // (no-op in wasm, where env vars are unavailable).
        std::env::var("IMG2BEZ_PHOTO_FAIR_DEV")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(PHOTO_FAIR_DEV)
    } else {
        simplify::KEEP_ALL_EXTREMA
    };
    result = constrain(
        &result,
        result
            .iter()
            .map(|p| simplify::remove_redundant_points(p, fair_dev))
            .collect(),
    );
    note("remove_redundant_points", &result);

    if config.grid > 0 {
        let grid = config.grid as f64;
        // Two-tier dyadic self-labeling snap when a coarser structure grid is
        // set (e.g. 8 over a fine grid of 2); otherwise a single-grid snap.
        result = constrain(
            &result,
            if config.structure_grid > config.grid {
                let structure = config.structure_grid as f64;
                result
                    .iter()
                    .map(|p| snap::to_two_tier_grid(p, grid, structure))
                    .collect()
            } else {
                result.iter().map(|p| snap::to_grid(p, grid)).collect()
            },
        );
        note("grid_snap", &result);
    }

    // H/V snap spares smooth inflection points (their near-axis tangents are
    // meant to stay diagonal) and corner anchors (forcing a stroke-end
    // corner handle onto an axis visibly reshapes a taper).
    result = constrain(
        &result,
        result
            .iter()
            .map(|p| {
                let keep = inflection::smooth_inflection_points(p);
                let corners = snap::corner_anchor_points(p);
                snap::hv_handles(
                    p,
                    HV_HANDLE_SNAP_THRESHOLD_DEG,
                    &keep,
                    &corners,
                )
            })
            .collect(),
    );
    note("hv_handles", &result);

    // Inflection anchoring runs after H/V snap so its off-axis handles
    // survive; the new point is grid-snapped here.
    let grid = config.grid.max(0) as f64;
    result = constrain(
        &result,
        result
            .iter()
            .map(|p| inflection::split_inflections(p, grid))
            .collect(),
    );
    note("split_inflections", &result);

    if config.chamfer_size > 0.0 {
        let size = config.chamfer_size;
        let min = config.chamfer_min_edge;
        result = constrain(
            &result,
            result
                .iter()
                .map(|p| chamfer::chamfer(p, size, min))
                .collect(),
        );
        note("chamfer", &result);
    }

    result =
        constrain(&result, result.iter().map(even::even_handles).collect());
    note("even_handles", &result);

    // Last geometric pass: clamp handles the stages above pushed outside
    // their magic triangle (H/V snap and inflection anchoring rotate handle
    // directions).
    // Endpoints move by at most one snap grid step between the fitted
    // reference and this pass.
    let pos_tol = f64::from(config.grid.max(config.structure_grid).max(1));
    result = constrain(
        &result,
        result
            .iter()
            .zip(&reference)
            .map(|(p, r)| even::cap_handles(p, r, pos_tol))
            .collect(),
    );
    note("cap_handles", &result);

    if config.grid > 0 {
        result = constrain(
            &result,
            result.iter().map(snap::round_handles).collect(),
        );
        note("round_handles", &result);
    }

    result
}
