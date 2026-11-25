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
pub(crate) mod snap;
mod straighten;

use kurbo::BezPath;

use crate::model::config::TraceOptions;
use crate::pipeline::vectorize::driver::{
    self, Acceptance, CapPass, PassDriver,
};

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
///
/// Every pass runs through [`driver::run_paths`]. `drivers` holds the
/// driver of every path (same order), from the fit stage; `None` when the
/// paths have no source boundary.
pub(crate) fn process(
    paths: &[BezPath],
    config: &TraceOptions,
    mut drivers: Option<&mut [PassDriver]>,
) -> Vec<BezPath> {
    let mut result = paths.to_vec();

    if config.fix_direction {
        result = driver::run_paths(
            drivers.as_deref_mut(),
            "fix_directions",
            Acceptance::Required,
            &result,
            direction::fix_directions,
        );
    }

    // Winding reversal preserves the fitted spline. The remaining passes
    // may replace cubics with lines or break curvature continuity.
    if config.faithful || config.mode == crate::TraceMode::SmoothG2 {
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
    result = driver::run_paths(
        drivers.as_deref_mut(),
        "flatten_straight_runs",
        Acceptance::PerSegment,
        &result,
        |paths| {
            constrain(
                paths,
                paths
                    .iter()
                    .map(straighten::flatten_straight_runs)
                    .collect(),
            )
        },
    );

    let fair_dev = if config.profile == crate::model::config::Profile::Photo {
        PHOTO_FAIR_DEV
    } else {
        simplify::KEEP_ALL_EXTREMA
    };
    result = driver::run_paths(
        drivers.as_deref_mut(),
        "remove_redundant_points",
        Acceptance::PerSegment,
        &result,
        |paths| {
            constrain(
                paths,
                paths
                    .iter()
                    .map(|p| simplify::remove_redundant_points(p, fair_dev))
                    .collect(),
            )
        },
    );

    let recover_caps = |drivers: Option<&mut [PassDriver]>,
                        paths: Vec<BezPath>,
                        pass: CapPass| {
        let Some(per_contour) =
            drivers.filter(|ds| ds.iter().any(PassDriver::has_pending_caps))
        else {
            return paths;
        };
        let proposals = per_contour
            .iter()
            .zip(&paths)
            .map(|(d, p)| d.cap_proposal(p, pass).unwrap_or_else(|| p.clone()))
            .collect();
        driver::run_paths(
            Some(per_contour),
            pass.name(),
            Acceptance::PerSegment,
            &paths,
            |paths| constrain(paths, proposals),
        )
    };
    result = recover_caps(drivers.as_deref_mut(), result, CapPass::Curved);

    if config.grid > 0 {
        let grid = config.grid as f64;
        // Two-tier dyadic self-labeling snap when a coarser structure grid is
        // set (e.g. 8 over a fine grid of 2); otherwise a single-grid snap.
        result = driver::run_paths(
            drivers.as_deref_mut(),
            "grid_snap",
            Acceptance::Required,
            &result,
            |paths| {
                constrain(
                    paths,
                    if config.structure_grid > config.grid {
                        let structure = config.structure_grid as f64;
                        paths
                            .iter()
                            .map(|p| snap::to_two_tier_grid(p, grid, structure))
                            .collect()
                    } else {
                        paths.iter().map(|p| snap::to_grid(p, grid)).collect()
                    },
                )
            },
        );
    }

    // H/V snap spares smooth inflection points (their near-axis tangents are
    // meant to stay diagonal) and corner anchors (forcing a stroke-end
    // corner handle onto an axis visibly reshapes a taper).
    result = driver::run_paths(
        drivers.as_deref_mut(),
        "hv_handles",
        Acceptance::PerJoint,
        &result,
        |paths| {
            constrain(
                paths,
                paths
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
            )
        },
    );

    // Inflection anchoring runs after H/V snap so its off-axis handles
    // survive; the new point is grid-snapped here.
    let grid = config.grid.max(0) as f64;
    result = driver::run_paths(
        drivers.as_deref_mut(),
        "split_inflections",
        Acceptance::PerSegment,
        &result,
        |paths| {
            constrain(
                paths,
                paths
                    .iter()
                    .map(|p| inflection::split_inflections(p, grid))
                    .collect(),
            )
        },
    );

    if config.chamfer_size > 0.0 {
        let size = config.chamfer_size;
        let min = config.chamfer_min_edge;
        result = driver::run_paths(
            drivers.as_deref_mut(),
            "chamfer",
            Acceptance::PerSegment,
            &result,
            |paths| {
                constrain(
                    paths,
                    paths
                        .iter()
                        .map(|p| chamfer::chamfer(p, size, min))
                        .collect(),
                )
            },
        );
    }

    result = driver::run_paths(
        drivers.as_deref_mut(),
        "even_handles",
        Acceptance::PerSegment,
        &result,
        |paths| {
            constrain(paths, paths.iter().map(even::even_handles).collect())
        },
    );

    // Clamp handles the stages above pushed outside
    // their magic triangle (H/V snap and inflection anchoring rotate handle
    // directions).
    result = driver::run_paths(
        drivers.as_deref_mut(),
        "cap_handles",
        Acceptance::PerSegment,
        &result,
        |paths| constrain(paths, paths.iter().map(even::cap_handles).collect()),
    );

    result = recover_caps(
        drivers.as_deref_mut(),
        result,
        CapPass::Mixed {
            grid: config.grid as f64,
            structure_grid: config.structure_grid as f64,
        },
    );

    if config.grid > 0 {
        result = driver::run_paths(
            drivers,
            "round_handles",
            Acceptance::Required,
            &result,
            |paths| {
                constrain(
                    paths,
                    paths.iter().map(snap::round_handles).collect(),
                )
            },
        );
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurbo::{Circle, Shape};

    #[test]
    fn grid_snap_within_half_a_step_is_accepted() {
        // A circle whose four on-curve points are off the 2-unit grid.
        let circle = Circle::new((200.3, 200.7), 100.4);
        let path = circle.to_path(0.01);
        let source: Vec<(f64, f64)> = (0..2048)
            .map(|i| {
                let a = i as f64 / 2048.0 * std::f64::consts::TAU;
                (
                    circle.center.x + circle.radius * a.cos(),
                    circle.center.y + circle.radius * a.sin(),
                )
            })
            .collect();
        // The snap moves a point by up to half a grid step on each axis
        // (1.4 units). It is kept even when that is more than the fit
        // tolerance (0.5 px here).
        for fit_tolerance in [0.5, 2.0] {
            let mut drivers =
                [PassDriver::new(&source, 1.0, fit_tolerance, false)];
            let snapped = driver::run_paths(
                Some(&mut drivers),
                "grid_snap",
                Acceptance::Required,
                std::slice::from_ref(&path),
                |paths| paths.iter().map(|p| snap::to_grid(p, 2.0)).collect(),
            );
            assert_eq!(snapped[0], snap::to_grid(&path, 2.0));
            assert_ne!(snapped[0], path, "the snap must move a point");
        }
        // The snapped outline is the accepted state: with a 2 px fit
        // tolerance the H/V snap that follows is kept.
        let mut drivers = [PassDriver::new(&source, 1.0, 2.0, false)];
        let snapped = driver::run_paths(
            Some(&mut drivers),
            "grid_snap",
            Acceptance::Required,
            std::slice::from_ref(&path),
            |paths| paths.iter().map(|p| snap::to_grid(p, 2.0)).collect(),
        );
        let hv = |p: &BezPath| {
            snap::hv_handles(p, HV_HANDLE_SNAP_THRESHOLD_DEG, &[], &[])
        };
        let after = driver::run_paths(
            Some(&mut drivers),
            "hv_handles",
            Acceptance::PerJoint,
            &snapped,
            |paths| paths.iter().map(hv).collect(),
        );
        assert_eq!(after[0], hv(&snapped[0]));
        assert_ne!(after[0], snapped[0], "the H/V snap must change a handle");
    }

    #[test]
    fn handle_cap_that_leaves_the_source_is_reverted() {
        // The counter top of a light `a`: vertical start, an inflection,
        // and an end tangent within a few degrees of the chord, so the
        // tangent rays meet just above the start node and the triangle
        // clamp collapses the start handle.
        let mut fitted = BezPath::new();
        fitted.move_to((153.0, 93.0));
        fitted.curve_to((153.0, 307.0), (484.0, 262.0), (602.0, 321.0));
        fitted.line_to((602.0, 188.0));
        fitted.close_path();
        let capped = even::cap_handles(&fitted);
        assert_ne!(capped, fitted, "the clamp must change the cubic");
        // The source boundary is the fitted outline itself.
        let mut source = Vec::new();
        kurbo::flatten(fitted.elements().iter().copied(), 0.01, |el| {
            if let kurbo::PathEl::MoveTo(p) | kurbo::PathEl::LineTo(p) = el {
                source.push((p.x, p.y));
            }
        });
        let mut drivers = [PassDriver::new(&source, 1.0, 2.0, false)];
        let kept = driver::run_paths(
            Some(&mut drivers),
            "cap_handles",
            Acceptance::PerSegment,
            std::slice::from_ref(&fitted),
            |paths| paths.iter().map(even::cap_handles).collect(),
        );
        assert_eq!(kept[0], fitted);
    }
}
