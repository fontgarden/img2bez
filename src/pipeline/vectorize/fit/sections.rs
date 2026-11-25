// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Stage 4: fit each piece between splits as a line or constrained cubic.

use kurbo::{Point, Vec2};

use crate::model::geom::line_seg;
use crate::pipeline::cleanup::snap::CORNER_HV_SNAP_DEG;

use super::super::nodes::{Node, NodeKind};
use super::fallback::fit_open_samples;
use super::reconstruct::{CornerFit, reconstruct_corners};
use super::{
    CONSTRAINED_FIT_TOLERANCE_FACTOR, ContourPlan, FREE_DIR_AXIS_SNAP_DEG,
    FittedContour, SHORT_STRAIGHT_MAX_DEVIATION, SHORT_STRAIGHT_MAX_SAMPLES,
    SplitKind, chord_deviation_pts,
};

// ── Stage 4: section fitting ─────────────────────────────────────────

/// The samples of every section of `plan` (the smoothed boundary from
/// one split to the next, both ends included), and whether the section is
/// a line.
fn plan_sections(plan: &ContourPlan) -> Vec<(Vec<Point>, bool)> {
    let smoothed = &plan.smoothed;
    let splits = &plan.splits;
    let n = smoothed.len();
    let ns = splits.len();
    (0..ns)
        .map(|si| {
            let a = splits[si];
            let b = splits[(si + 1) % ns];
            let len = {
                let d = (b.idx + n - a.idx) % n;
                if d == 0 { n } else { d }
            };
            let samples: Vec<Point> = (0..=len)
                .map(|k| {
                    let (x, y) = smoothed[(a.idx + k) % n];
                    Point::new(x, y)
                })
                .collect();
            let line = plan
                .line_sections
                .iter()
                .any(|&(ra, rb)| ra == a.idx && rb == b.idx);
            // Short straight sections are lines; run detection cannot see
            // them (the rounding zones leave no clean interior to grow
            // from).
            let short_straight = samples.len() <= SHORT_STRAIGHT_MAX_SAMPLES
                && chord_deviation_pts(&samples)
                    <= SHORT_STRAIGHT_MAX_DEVIATION;
            let is_line = line || short_straight || samples.len() < 3;
            (samples, is_line)
        })
        .collect()
}

/// The reconstructed corner of every split of `plan` that is a corner, as
/// the section fit places it (`None` for the other splits and for corners
/// that stay on the smoothed boundary).
pub(in crate::pipeline::vectorize) fn plan_corner_fits(
    plan: &ContourPlan,
) -> Vec<Option<CornerFit>> {
    let is_line: Vec<bool> =
        plan_sections(plan).iter().map(|(_, line)| *line).collect();
    reconstruct_corners(plan, &plan.splits, &is_line)
}

/// Fit every piece between adjacent splits: straight runs and short
/// near-straight sections become lines; curved sections try one
/// constrained cubic, then an inflection-split pair, then
/// `fit_open_samples` subdivision. A corner split takes its position and
/// tangents from `reconstruct_corners`.
pub(super) fn fit_sections(
    plan: &ContourPlan,
    accuracy: f64,
) -> (FittedContour, Vec<Node>) {
    let splits = &plan.splits;
    let ns = splits.len();
    let sections = plan_sections(plan);
    let is_line_section: Vec<bool> =
        sections.iter().map(|(_, line)| *line).collect();
    let corners = reconstruct_corners(plan, splits, &is_line_section);
    let zone = plan.rounding.smoothed_zone();

    let mut segs: Vec<[Point; 4]> = Vec::new();
    let mut is_line: Vec<bool> = Vec::new();
    let mut joint_kind: Vec<SplitKind> = Vec::new();
    // Split `si` is node `si`; joints that the fitter adds get the
    // numbers after the splits. A reconstructed corner moves its split
    // and keeps its node.
    let mut node: Vec<Node> = Vec::new();
    let mut serial = ns as u32;
    let mut fitter_joint = || {
        serial += 1;
        Node::inserted(serial - 1, NodeKind::FitterJoint, "fit_sections")
    };
    for (si, (samples, line)) in sections.iter().enumerate() {
        let a = splits[si];
        let b = splits[(si + 1) % ns];
        let (corner_a, corner_b) = (corners[si], corners[(si + 1) % ns]);
        if *line {
            let start = corner_a.map_or(samples[0], |c| c.point);
            let end = corner_b.map_or(samples[samples.len() - 1], |c| c.point);
            segs.push(line_seg(start, end));
            is_line.push(true);
            joint_kind.push(a.kind);
            node.push(Node::selected(si as u32, a.kind));
            continue;
        }
        let (samples, start_tangent, end_tangent) = section_fit_input(
            samples,
            (a.kind, b.kind),
            (corner_a, corner_b),
            zone,
        );
        let samples = &samples;
        let tol = accuracy * CONSTRAINED_FIT_TOLERANCE_FACTOR;
        let (single, err) =
            constrained_cubic_fit(samples, start_tangent, end_tangent);
        if err <= tol {
            segs.push(single);
            is_line.push(false);
            joint_kind.push(a.kind);
            node.push(Node::selected(si as u32, a.kind));
        } else if let Some((pair, pair_lines)) =
            fit_split_at_inflection(samples, start_tangent, end_tangent, tol)
        {
            // The section spans a curvature-sign change one cubic
            // can't bridge: split at the inflection like a designer
            // would; a flank too short for its own cubic is a line.
            for (k, seg) in pair.iter().enumerate() {
                segs.push(*seg);
                is_line.push(pair_lines[k]);
                joint_kind.push(if k == 0 {
                    a.kind
                } else {
                    SplitKind::FitterJoint
                });
                node.push(if k == 0 {
                    Node::selected(si as u32, a.kind)
                } else {
                    fitter_joint()
                });
            }
        } else {
            let fitted = fit_open_samples(samples, accuracy);
            if std::env::var("IMG2BEZ_DEBUG_FIT").is_ok() {
                eprintln!(
                    "    section {}..{} ({} samples): \
                     constrained err {:.2}px -> {} fallback cubics",
                    a.idx,
                    b.idx,
                    samples.len(),
                    err,
                    fitted.len(),
                );
            }
            for (k, seg) in fitted.iter().enumerate() {
                segs.push(*seg);
                is_line.push(false);
                joint_kind.push(if k == 0 {
                    a.kind
                } else {
                    SplitKind::FitterJoint
                });
                node.push(if k == 0 {
                    Node::selected(si as u32, a.kind)
                } else {
                    fitter_joint()
                });
            }
        }
    }
    (
        FittedContour {
            segs,
            is_line,
            joint_kind,
        },
        node,
    )
}

/// The samples and the two end tangents that a curved section is fitted
/// to. `samples` are the smoothed samples from the start split to the end
/// split, `kinds` the kinds of the two splits, `corners` their
/// reconstructed corners and `zone` the smoothed rounding zone of the
/// plan. The start tangent is the travel direction at the start, the end
/// tangent the backward direction at the end (as `constrained_cubic_fit`
/// takes them).
pub(in crate::pipeline::vectorize) fn section_fit_input(
    samples: &[Point],
    kinds: (SplitKind, SplitKind),
    corners: (Option<CornerFit>, Option<CornerFit>),
    zone: usize,
) -> (Vec<Point>, Vec2, Vec2) {
    let last = samples.len() - 1;
    let start = corners.0.map_or(samples[0], |c| c.point);
    let end = corners.1.map_or(samples[last], |c| c.point);
    // A reconstructed tangent gets the axis snap that `hv_handles` gives
    // a corner handle later, so the section is fitted with the direction
    // that the outline keeps.
    let snap = |d: Vec2| axis_snap(d, CORNER_HV_SNAP_DEG);
    let leaving = corners.0.and_then(|c| c.leaving).map(snap);
    let arriving = corners.1.and_then(|c| c.arriving).map(snap);
    // The smoothed samples inside the zone of a reconstructed corner are
    // on the rounding, not on the section: the fit skips them.
    let lead = if leaving.is_some() { zone } else { 1 };
    let trail = if arriving.is_some() { zone } else { 1 };
    let (lead, trail) = if lead + trail < last {
        (lead, trail)
    } else {
        (1, 1)
    };
    let mut fit: Vec<Point> = Vec::with_capacity(samples.len());
    fit.push(start);
    if lead + trail <= last {
        fit.extend_from_slice(&samples[lead..=last - trail]);
    }
    fit.push(end);
    let start_tangent =
        leaving.unwrap_or_else(|| constrained_end_tangent(&fit, kinds.0, true));
    let end_tangent = arriving
        .map_or_else(|| constrained_end_tangent(&fit, kinds.1, false), |d| -d);
    (fit, start_tangent, end_tangent)
}

/// Tangent direction at a section end, honoring the split's constraint.
/// `at_start = true` returns the travel direction at the first sample;
/// `at_start = false` the BACKWARD direction at the last (matching
/// `constrained_cubic_fit`'s end_tangent). The direction of a
/// reconstructed corner comes from `reconstruct_corners` instead.
fn constrained_end_tangent(
    samples: &[Point],
    kind: SplitKind,
    at_start: bool,
) -> Vec2 {
    let n = samples.len();
    let w = 6.min(n - 1);
    let raw = if at_start {
        samples[w] - samples[0]
    } else {
        samples[n - 1 - w] - samples[n - 1]
    };
    let raw = if raw.hypot() < 1e-9 {
        Vec2::new(1.0, 0.0)
    } else {
        raw.normalize()
    };
    match kind {
        // An extremum's tangent is forced onto its axis; the sign keeps
        // the measured heading.
        SplitKind::ExtremumX => Vec2::new(0.0, raw.y.signum()), // vertical
        SplitKind::ExtremumY => Vec2::new(raw.x.signum(), 0.0), // horizontal
        _ => axis_snap(raw, FREE_DIR_AXIS_SNAP_DEG),
    }
}

/// `dir` (a unit vector) on the nearest axis when it is within `band_deg`
/// of that axis; otherwise `dir`.
fn axis_snap(dir: Vec2, band_deg: f64) -> Vec2 {
    let slope = band_deg.to_radians().tan();
    if dir.x.abs() > dir.y.abs() && dir.y.abs() <= dir.x.abs() * slope {
        Vec2::new(dir.x.signum(), 0.0)
    } else if dir.y.abs() > dir.x.abs() && dir.x.abs() <= dir.y.abs() * slope {
        Vec2::new(0.0, dir.y.signum())
    } else {
        dir
    }
}

/// Constrained cubic fit, graphics-gems style: tangent DIRECTIONS are
/// fixed (`start_tangent` = travel at start, `end_tangent` = backward at
/// end), only the two handle lengths are solved (least squares + Newton
/// reparameterization). Fixed tangents make the fit robust for type work
/// and give exactly H/V handles at extrema by construction.
pub(in crate::pipeline::vectorize) fn constrained_cubic_fit(
    samples: &[Point],
    start_tangent: Vec2,
    end_tangent: Vec2,
) -> ([Point; 4], f64) {
    let n = samples.len();
    let p0 = samples[0];
    let p3 = samples[n - 1];
    let chord = (p3 - p0).hypot();

    // Chord-length parameterization.
    let mut ts = Vec::with_capacity(n);
    let mut acc = 0.0;
    ts.push(0.0);
    for i in 1..n {
        acc += (samples[i] - samples[i - 1]).hypot();
        ts.push(acc);
    }
    let total = acc.max(1e-12);
    for t in &mut ts {
        *t /= total;
    }

    let bez = |a: f64, b: f64, t: f64| -> Point {
        let mt = 1.0 - t;
        let b0 = mt * mt * mt;
        let b1 = 3.0 * mt * mt * t;
        let b2 = 3.0 * mt * t * t;
        let b3 = t * t * t;
        let p1 = p0 + start_tangent * a;
        let p2 = p3 + end_tangent * b;
        Point::new(
            b0 * p0.x + b1 * p1.x + b2 * p2.x + b3 * p3.x,
            b0 * p0.y + b1 * p1.y + b2 * p2.y + b3 * p3.y,
        )
    };

    let mut alpha = chord / 3.0;
    let mut beta = chord / 3.0;
    for _round in 0..3 {
        // Linear least squares for (alpha, beta) at fixed parameters.
        let (mut xx, mut xy, mut yy, mut xd, mut yd) =
            (0.0, 0.0, 0.0, 0.0, 0.0);
        for (i, &t) in ts.iter().enumerate() {
            let mt = 1.0 - t;
            let b1 = 3.0 * mt * mt * t;
            let b2 = 3.0 * mt * t * t;
            let base = Point::new(
                (mt * mt * mt + b1) * p0.x + (b2 + t * t * t) * p3.x,
                (mt * mt * mt + b1) * p0.y + (b2 + t * t * t) * p3.y,
            );
            let x = start_tangent * b1;
            let y = end_tangent * b2;
            let d = samples[i] - base;
            xx += x.dot(x);
            xy += x.dot(y);
            yy += y.dot(y);
            xd += x.dot(d);
            yd += y.dot(d);
        }
        let det = xx * yy - xy * xy;
        if det.abs() > 1e-12 {
            alpha = (xd * yy - yd * xy) / det;
            beta = (xx * yd - xy * xd) / det;
        }
        let min_len = (chord * 0.02).max(1e-6);
        // A section that starts and ends on the same sample has a zero
        // chord, so the upper bound must not go below the lower bound.
        let max_len = (chord * 1.2).max(min_len);
        alpha = alpha.clamp(min_len, max_len);
        beta = beta.clamp(min_len, max_len);

        // Newton reparameterization toward nearest points.
        for (i, t) in ts.iter_mut().enumerate() {
            let tt = *t;
            let p = bez(alpha, beta, tt);
            let eps = 1e-4;
            let dp = (bez(alpha, beta, (tt + eps).min(1.0))
                - bez(alpha, beta, (tt - eps).max(0.0)))
                * (1.0 / (2.0 * eps));
            let diff = p - samples[i];
            let denom = dp.dot(dp);
            if denom > 1e-12 {
                *t = (tt - diff.dot(dp) / denom).clamp(0.0, 1.0);
            }
        }
        ts[0] = 0.0;
        let last = ts.len() - 1;
        ts[last] = 1.0;
    }

    let p1 = p0 + start_tangent * alpha;
    let p2 = p3 + end_tangent * beta;
    let max_err = ts
        .iter()
        .enumerate()
        .map(|(i, &t)| (bez(alpha, beta, t) - samples[i]).hypot())
        .fold(0.0, f64::max);
    ([p0, p1, p2, p3], max_err)
}

/// Try to fit a failing section as two constrained cubics split at its
/// dominant curvature-sign change. Returns None when no usable inflection
/// exists or the halves still miss the tolerance.
pub(in crate::pipeline::vectorize) fn fit_split_at_inflection(
    samples: &[Point],
    start_tangent: Vec2,
    end_tangent: Vec2,
    tol: f64,
) -> Option<([[Point; 4]; 2], [bool; 2])> {
    let n = samples.len();
    if n < 24 {
        return None;
    }
    // Smoothed signed turn per sample (curvature proxy).
    let radius = 6usize;
    let kappa: Vec<f64> = (0..n)
        .map(|i| {
            let lo = i.saturating_sub(radius);
            let hi = (i + radius).min(n - 1);
            let a = samples[lo];
            let m = samples[i];
            let b = samples[hi];
            let u = m - a;
            let w = b - m;
            u.cross(w).atan2(u.dot(w))
        })
        .collect();
    // Best zero crossing: maximize the smaller |kappa| swing on each side.
    let margin = 8usize;
    let mut best: Option<(usize, f64)> = None;
    for k in margin..n - margin {
        if kappa[k] * kappa[k + 1] < 0.0 {
            let left = kappa[..=k].iter().map(|v| v.abs()).fold(0.0, f64::max);
            let right =
                kappa[k + 1..].iter().map(|v| v.abs()).fold(0.0, f64::max);
            let strength = left.min(right);
            if best.is_none() || strength > best.unwrap().1 {
                best = Some((k, strength));
            }
        }
    }
    let (k, _) = best?;
    // Free tangent at the split, shared by both halves for G1.
    let w = 6.min(k).min(n - 1 - k);
    let dir = (samples[k + w] - samples[k - w]).normalize();

    // A flank too short for a meaningful cubic becomes a LINE, the long
    // piece's tangent constrained to it — the corner + short line + curve
    // structure a designer draws at a crotch.
    let min_piece = 18usize;
    if k < min_piece
        && chord_deviation_pts(&samples[..=k]) <= SHORT_STRAIGHT_MAX_DEVIATION
    {
        let line_dir = (samples[k] - samples[0]).normalize();
        let (right_seg, right_err) =
            constrained_cubic_fit(&samples[k..], line_dir, end_tangent);
        if right_err <= tol {
            return Some((
                [line_seg(samples[0], samples[k]), right_seg],
                [true, false],
            ));
        }
    }
    if n - 1 - k < min_piece
        && chord_deviation_pts(&samples[k..]) <= SHORT_STRAIGHT_MAX_DEVIATION
    {
        let line_dir = (samples[n - 1] - samples[k]).normalize();
        let (left_seg, left_err) =
            constrained_cubic_fit(&samples[..=k], start_tangent, -line_dir);
        if left_err <= tol {
            return Some((
                [left_seg, line_seg(samples[k], samples[n - 1])],
                [false, true],
            ));
        }
    }

    let (left_seg, left_err) =
        constrained_cubic_fit(&samples[..=k], start_tangent, -dir);
    let (right_seg, right_err) =
        constrained_cubic_fit(&samples[k..], dir, end_tangent);
    if left_err.max(right_err) <= tol {
        Some(([left_seg, right_seg], [false, false]))
    } else {
        None
    }
}
