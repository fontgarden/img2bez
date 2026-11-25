// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Stages 1-3 of tracing: resampling, smoothing, and structure planning.

use super::corners::short_axis_cap;
use crate::pipeline::vectorize::subpixel::SubpixelContour;

use super::corners::{
    count_turn_spikes, detect_corners, detect_round_corner_brackets,
};
use super::reconstruct::{
    GAUSSIAN_SUPPORT_SIGMAS, Rounding, retain_sharp_corners,
};
use super::runs::detect_straight_runs;
use super::{
    CORNER_WINDOW, CURVATURE_SIGMA, ContourPlan, EXTREMUM_PROMINENCE,
    EXTREMUM_PROMINENCE_FRAC, EXTREMUM_REFINE_WINDOW, EXTREMUM_SPACING_FRAC,
    EXTREMUM_STANDOFF, INFLECTION_BOUNDARY_MARGIN, INFLECTION_MAX_RADIUS,
    INFLECTION_MIN_SIDE_TURN_DEG, INFLECTION_REACH, INFLECTION_STANDOFF,
    INFLECTION_STANDOFF_FRAC, MAX_MEAN_ABS_TURN, MIN_SAMPLES_PER_CORNER,
    PlanOutcome, SAMPLE_SPACING, SMOOTH_SIGMA, SPLIT_SNAP_SAMPLES, Split,
    SplitKind,
};

/// Mean absolute turn that a small closed contour may have, as a multiple
/// of the 2*pi/n floor of a convex loop with n samples.
const SMALL_LOOP_TURN_ALLOWANCE: f64 = 1.5;

/// The outputs of the current structure detectors for one contour, before
/// the standoff filters and the round anchoring of [`plan_contour`].
pub(in crate::pipeline::vectorize) struct Detections {
    /// The ring resampled at `SAMPLE_SPACING`, before smoothing.
    pub(in crate::pipeline::vectorize) resampled: Vec<(f64, f64)>,
    pub(in crate::pipeline::vectorize) smoothed: Vec<(f64, f64)>,
    pub(in crate::pipeline::vectorize) turns: Vec<f64>,
    /// Smoothing sigma (samples) after the adaptive escalation.
    pub(in crate::pipeline::vectorize) sigma: f64,
    /// The smoothing and edge rounding that the corner reconstruction uses.
    pub(in crate::pipeline::vectorize) rounding: Rounding,
    pub(in crate::pipeline::vectorize) corners: Vec<usize>,
    pub(in crate::pipeline::vectorize) brackets: Vec<Split>,
    pub(in crate::pipeline::vectorize) rounds: Vec<(usize, usize)>,
    /// Straight runs after the arc-chain filter, before snapping.
    pub(in crate::pipeline::vectorize) runs: Vec<(usize, usize)>,
    /// Corner, bracket and snapped run-end splits.
    pub(in crate::pipeline::vectorize) splits: Vec<Split>,
    pub(in crate::pipeline::vectorize) line_sections: Vec<(usize, usize)>,
    /// Extrema and inflections found inside the curved pieces, in the
    /// order of the standoff decision (strongest first).
    pub(in crate::pipeline::vectorize) extra: Vec<Split>,
}

/// Stages 1-3 of `trace_contour`: resample, adaptively smooth, and decide the
/// structure (corners, straight runs, extrema, inflections).
pub(in crate::pipeline::vectorize) fn plan_contour(
    contour: &SubpixelContour,
    config: &crate::TraceOptions,
    raster: Option<&crate::pipeline::vectorize::refine::RasterTarget>,
    edge_softness: f64,
) -> PlanOutcome {
    let Some(Detections {
        resampled,
        smoothed,
        turns,
        sigma,
        rounding,
        rounds,
        mut splits,
        mut line_sections,
        extra,
        ..
    }) = detect_structure(contour, config, raster, edge_softness)
    else {
        return PlanOutcome::TooSmall;
    };
    let n = smoothed.len();
    // Sampling and Gaussian smoothing can merge the two corners of a
    // narrow terminal. Recover it before spacing the neighboring extrema.
    let mut cap_corners = Vec::new();
    if raster.is_some() && !config.soft_source {
        for pos in 0..splits.len() {
            let corner = splits[pos];
            if corner.kind != SplitKind::Corner {
                continue;
            }
            let Some(cap) = short_axis_cap(&resampled, corner.idx) else {
                continue;
            };
            // Preserve previously planned runs and nearby corners or rounds.
            if line_sections
                .iter()
                .any(|&(a, b)| a == corner.idx || b == corner.idx)
                || splits.iter().any(|s| {
                    let d = (s.idx + n - corner.idx) % n;
                    d != 0 && d.min(n - d) <= SPLIT_SNAP_SAMPLES
                })
            {
                continue;
            }
            let [(a, _), (b, _)] = cap;
            splits[pos].idx = a;
            splits.push(Split {
                idx: b,
                kind: SplitKind::Corner,
            });
            line_sections.push((a, b));
            cap_corners.extend(cap);
        }
    }
    // An extremum on a designed round marks the round as a corner split
    // would, so it keeps the corner standoff against other extrema.
    let in_round = |i: usize| {
        rounds
            .iter()
            .any(|&(a, b)| (i + n - a) % n <= (b + n - a) % n)
    };
    for s in extra {
        let clear = !splits.iter().any(|q| {
            let d = (s.idx + n - q.idx) % n;
            let d = d.min(n - d);
            let standoff = match (s.kind, q.kind) {
                (SplitKind::Inflection, _) => INFLECTION_STANDOFF
                    .max((n as f64 * INFLECTION_STANDOFF_FRAC) as usize),
                // An "extremum" next to a straight run is line edge
                // noise; one next to a corner is real structure.
                (_, SplitKind::Tangent) => SPLIT_SNAP_SAMPLES,
                // Extremum vs extremum: scale the spacing with the ring.
                (
                    SplitKind::ExtremumX | SplitKind::ExtremumY,
                    SplitKind::ExtremumX | SplitKind::ExtremumY,
                ) if !in_round(s.idx) && !in_round(q.idx) => EXTREMUM_STANDOFF
                    .max((n as f64 * EXTREMUM_SPACING_FRAC) as usize),
                _ => EXTREMUM_STANDOFF,
            };
            d <= standoff
        });
        if clear {
            splits.push(s);
        }
    }
    splits.sort_by_key(|s| s.idx);
    anchor_rounds(&mut splits, &rounds, &turns, n);

    if std::env::var("IMG2BEZ_DEBUG_FIT").is_ok() {
        let mean_turn = turns.iter().map(|t| t.abs()).sum::<f64>() / n as f64;
        eprintln!(
            "  fit: contour n={} splits={} ({} corners, {} runs) \
             sigma={:.1} mean_turn={:.3}",
            n,
            splits.len(),
            splits
                .iter()
                .filter(|s| s.kind == SplitKind::Corner)
                .count(),
            line_sections.len(),
            sigma,
            mean_turn,
        );
        for s in &splits {
            eprintln!(
                "    split[{}] = ({:.1}, {:.1}) {:?}",
                s.idx, smoothed[s.idx].0, smoothed[s.idx].1, s.kind
            );
        }
        for &(a, b) in &line_sections {
            eprintln!("    line_section {}..{}", a, b);
        }
    }

    if splits.is_empty() {
        return PlanOutcome::NoSplits { smoothed };
    }

    PlanOutcome::Plan(ContourPlan {
        smoothed,
        boundary: resampled,
        cap_corners,
        rounding,
        splits,
        line_sections,
    })
}

/// Run the current structure detectors on one contour: resampling,
/// adaptive smoothing, corners, brackets and rounds, straight runs, and
/// the extrema and inflections inside the curved pieces. `None` when the
/// contour has too few samples to plan.
pub(in crate::pipeline::vectorize) fn detect_structure(
    contour: &SubpixelContour,
    config: &crate::TraceOptions,
    raster: Option<&crate::pipeline::vectorize::refine::RasterTarget>,
    edge_softness: f64,
) -> Option<Detections> {
    let corner_deg = config.corner_threshold_deg;
    let head = crate::ml::heads::Head::for_trace(config);
    let resampled = resample_closed(&contour.points, SAMPLE_SPACING);
    let n = resampled.len();
    if n < 12 {
        return None;
    }
    // Stage 1: adaptive smoothing — escalate sigma until the boundary
    // reads as clean type geometry. Clamp: `smoothing` is a public field;
    // zero would NaN the kernel, huge would overflow it.
    let mut sigma = (SMOOTH_SIGMA * config.smoothing).clamp(0.05, 50.0);
    let mut smoothed = gaussian_smooth_closed(&resampled, sigma);
    let mut turns = vertex_turns(&smoothed);
    // A closed loop turns by 2*pi in total, so the mean absolute turn of
    // even a perfect circle is 2*pi/n. On a small contour that floor is
    // above MAX_MEAN_ABS_TURN, and without this allowance the smoothing
    // always escalated and shrank the contour.
    let max_mean_turn = MAX_MEAN_ABS_TURN
        .max(SMALL_LOOP_TURN_ALLOWANCE * std::f64::consts::TAU / n as f64);
    for _ in 0..4 {
        let mean_turn = turns.iter().map(|t| t.abs()).sum::<f64>() / n as f64;
        if mean_turn <= max_mean_turn
            && count_turn_spikes(&turns, n, corner_deg)
                <= n / MIN_SAMPLES_PER_CORNER
        {
            break;
        }
        sigma *= 1.8;
        smoothed = gaussian_smooth_closed(&resampled, sigma);
        turns = vertex_turns(&smoothed);
    }
    let rounding = Rounding {
        smooth_sigma: sigma,
        edge_sigma: edge_softness,
    };
    let mut corners = detect_corners(
        &turns,
        &smoothed,
        head,
        corner_deg,
        sigma,
        config.corner_smear,
        CORNER_WINDOW,
    );
    // The raster spreads the turn of a corner before the smoothing does:
    // the two Gaussians compose, and their variances add. A second
    // detection with windows for the combined deviation finds the corners
    // that a soft raster spread too far for the first one. A tight curve
    // passes those wider windows too, so each added candidate is measured
    // on the boundary (`retain_sharp_corners`).
    let turn_sigma = rounding.turn_sigma();
    let wide_window = CORNER_WINDOW
        .max((GAUSSIAN_SUPPORT_SIGMAS * turn_sigma).ceil() as usize);
    let added: Vec<usize> = detect_corners(
        &turns,
        &smoothed,
        head,
        corner_deg,
        turn_sigma,
        config.corner_smear,
        wide_window,
    )
    .into_iter()
    .filter(|&c| {
        corners.iter().all(|&k| {
            let d = (c + n - k) % n;
            d.min(n - d) > wide_window
        })
    })
    .collect();
    if !added.is_empty() {
        corners.extend(retain_sharp_corners(
            added, &corners, &resampled, &rounding, corner_deg,
        ));
        corners.sort_unstable();
    }
    // Soft photographic sources keep their tight ink rounds smooth: the
    // rounding is wear, not a designed vertex.
    let (brackets, rounds) = if config.soft_source {
        (Vec::new(), Vec::new())
    } else {
        detect_round_corner_brackets(
            &turns, &smoothed, &corners, n, corner_deg, turn_sigma, raster,
        )
    };
    let runs = detect_straight_runs(&smoothed, &turns, &corners, n);

    // Stage 3: assemble splits. Run endpoints snap onto nearby existing
    // splits so corner-rounding zones don't produce curve slivers.
    let mut splits: Vec<Split> = corners
        .iter()
        .map(|&i| Split {
            idx: i,
            kind: SplitKind::Corner,
        })
        .collect();
    let brackets_out = brackets.clone();
    splits.extend(brackets);
    let mut line_sections: Vec<(usize, usize)> = Vec::new();
    for &(a, b) in &runs {
        let a = snap_to_existing(a, &splits, n);
        let b = snap_to_existing(b, &splits, n);
        if a == b {
            continue;
        }
        for idx in [a, b] {
            if !splits.iter().any(|s| s.idx == idx) {
                splits.push(Split {
                    idx,
                    kind: SplitKind::Tangent,
                });
            }
        }
        line_sections.push((a, b));
    }
    splits.sort_by_key(|s| s.idx);
    splits.dedup_by_key(|s| s.idx);

    // Stage 3 (continued): extrema + inflections inside curved pieces.
    let base = splits.clone();
    // Each candidate carries the strength that decides it against a
    // conflicting one (see the standoff pass below).
    let mut extra: Vec<(Split, f64)> = Vec::new();
    let pieces: Vec<(usize, usize)> = if base.is_empty() {
        // Whole contour: scan twice with a half-rotation so an extremum
        // at the contour origin is not lost in the scan margins; the
        // standoff merge dedupes.
        vec![(0, n), (n / 2, n)]
    } else {
        (0..base.len())
            .map(|i| {
                let a = base[i].idx;
                let b = base[(i + 1) % base.len()].idx;
                let len = (b + n - a) % n;
                (a, if len == 0 { n } else { len })
            })
            .collect()
    };
    for &(start, len) in &pieces {
        if line_sections
            .iter()
            .any(|&(a, b)| a == start && (b + n - a) % n == len % n)
        {
            continue; // straight piece: no interior points
        }
        extra.extend(
            find_extrema(&smoothed, &turns, start, len, n)
                .into_iter()
                .map(|s| {
                    // An extremum at a tighter turn is the stronger one.
                    let turn: f64 = (0..=2 * EXTREMUM_STANDOFF)
                        .map(|k| {
                            turns[(s.idx + n * 2 + k - EXTREMUM_STANDOFF) % n]
                        })
                        .sum();
                    (s, turn.abs())
                }),
        );
        extra.extend(find_inflections(&turns, &smoothed, start, len, n));
    }
    // Decide conflicts by strength, not by scan order: extrema (both axes
    // alike) before inflections, the stronger first, ties by geometry.
    let center = super::sample_center(&smoothed);
    let rank = |s: &Split| u8::from(s.kind == SplitKind::Inflection);
    extra.sort_by(|a, b| {
        rank(&a.0).cmp(&rank(&b.0)).then_with(|| {
            super::cmp_by_strength(
                (b.1, smoothed[b.0.idx]),
                (a.1, smoothed[a.0.idx]),
                center,
            )
        })
    });
    let extra: Vec<Split> = extra.into_iter().map(|(s, _)| s).collect();
    Some(Detections {
        resampled,
        smoothed,
        turns,
        sigma,
        rounding,
        corners,
        brackets: brackets_out,
        rounds,
        runs,
        splits,
        line_sections,
        extra,
    })
}

/// A designed round has no corner split, so the fitter carries its turn
/// inside a curve piece. A cubic can hold a round together with a flank
/// that bends the same way. When the flank bends the other way, the piece
/// holds an inflection as well: the cubic cuts the round short, and
/// refinement can merge the piece across the next inflection split because
/// the convex turn of the round outweighs the concave flank. When one
/// piece holds a whole round, split it at each end of the round where the
/// flank within the inflection reach turns against the round.
fn anchor_rounds(
    splits: &mut Vec<Split>,
    rounds: &[(usize, usize)],
    turns: &[f64],
    n: usize,
) {
    if splits.is_empty() {
        return;
    }
    let turn_sum = |from: usize, len: usize| -> f64 {
        (0..len).map(|k| turns[(from + k) % n]).sum()
    };
    let min_turn = INFLECTION_MIN_SIDE_TURN_DEG.to_radians();
    let mut added = Vec::new();
    for &(start, end) in rounds {
        // The splits on either side of `start`.
        let after = splits.iter().position(|s| s.idx > start).unwrap_or(0);
        let next = splits[after].idx;
        let prev = splits[(after + splits.len() - 1) % splits.len()].idx;
        let to_end = (end + n - start) % n;
        let to_next = (next + n - start) % n;
        let from_prev = (start + n - prev) % n;
        // A split inside the round already divides its turn.
        if to_next <= to_end || (from_prev == 0 && splits.len() > 1) {
            continue;
        }
        let round_turn = turn_sum(start, to_end + 1);
        let lead_len = from_prev.saturating_sub(1).min(INFLECTION_REACH);
        let lead_turn = turn_sum((start + n - lead_len) % n, lead_len);
        let trail_len = (to_next - to_end - 1).min(INFLECTION_REACH);
        let trail_turn = turn_sum((end + 1) % n, trail_len);
        for (flank_turn, idx) in [(lead_turn, start), (trail_turn, end)] {
            if flank_turn * round_turn < 0.0 && flank_turn.abs() >= min_turn {
                added.push(Split {
                    idx,
                    kind: SplitKind::FitterJoint,
                });
            }
        }
    }
    splits.extend(added);
    splits.sort_by_key(|s| s.idx);
    splits.dedup_by_key(|s| s.idx);
}

// ── Stage 1: resampling and smoothing ────────────────────────────────

/// Resample a closed polyline at uniform arc-length spacing.
fn resample_closed(points: &[(f64, f64)], spacing: f64) -> Vec<(f64, f64)> {
    let n = points.len();
    let mut cumulative = Vec::with_capacity(n + 1);
    cumulative.push(0.0);
    let mut total = 0.0;
    for i in 0..n {
        let (x0, y0) = points[i];
        let (x1, y1) = points[(i + 1) % n];
        total += ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
        cumulative.push(total);
    }
    if total < spacing * 4.0 {
        return points.to_vec();
    }
    let count = (total / spacing).round() as usize;
    let step = total / count as f64;
    let mut out = Vec::with_capacity(count);
    let mut seg = 0usize;
    for k in 0..count {
        let target = k as f64 * step;
        while cumulative[seg + 1] < target && seg + 1 < n {
            seg += 1;
        }
        let seg_len = cumulative[seg + 1] - cumulative[seg];
        let t = if seg_len > 1e-12 {
            (target - cumulative[seg]) / seg_len
        } else {
            0.0
        };
        let (x0, y0) = points[seg];
        let (x1, y1) = points[(seg + 1) % n];
        out.push((x0 + t * (x1 - x0), y0 + t * (y1 - y0)));
    }
    out
}

/// Gaussian-smooth a closed polyline (sigma in samples, cyclic kernel).
pub(in crate::pipeline::vectorize) fn gaussian_smooth_closed(
    points: &[(f64, f64)],
    sigma: f64,
) -> Vec<(f64, f64)> {
    let n = points.len();
    let radius = (sigma * GAUSSIAN_SUPPORT_SIGMAS).ceil() as i64;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0;
    for k in -radius..=radius {
        let w = (-(k as f64).powi(2) / (2.0 * sigma * sigma)).exp();
        kernel.push(w);
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }
    (0..n)
        .map(|i| {
            let mut x = 0.0;
            let mut y = 0.0;
            for (ki, k) in (-radius..=radius).enumerate() {
                let j = ((i as i64 + k).rem_euclid(n as i64)) as usize;
                x += kernel[ki] * points[j].0;
                y += kernel[ki] * points[j].1;
            }
            (x, y)
        })
        .collect()
}

/// Per-vertex turn angles (radians) of a closed polyline.
pub(in crate::pipeline::vectorize) fn vertex_turns(
    smoothed: &[(f64, f64)],
) -> Vec<f64> {
    let n = smoothed.len();
    (0..n)
        .map(|i| {
            let p = smoothed[(i + n - 1) % n];
            let c = smoothed[i];
            let nx = smoothed[(i + 1) % n];
            let u = (c.0 - p.0, c.1 - p.1);
            let w = (nx.0 - c.0, nx.1 - c.1);
            (u.0 * w.1 - u.1 * w.0).atan2(u.0 * w.0 + u.1 * w.1)
        })
        .collect()
}

/// Snap `idx` to the nearest existing split within SPLIT_SNAP_SAMPLES,
/// or return it unchanged.
fn snap_to_existing(idx: usize, splits: &[Split], n: usize) -> usize {
    splits
        .iter()
        .map(|s| {
            let d = (idx + n - s.idx) % n;
            (d.min(n - d), s.idx)
        })
        .filter(|&(d, _)| d <= SPLIT_SNAP_SAMPLES)
        .min_by_key(|&(d, _)| d)
        .map(|(_, idx)| idx)
        .unwrap_or(idx)
}

/// Local x/y extrema with sufficient prominence inside a cyclic piece.
fn find_extrema(
    smoothed: &[(f64, f64)],
    turns: &[f64],
    start: usize,
    len: usize,
    n: usize,
) -> Vec<Split> {
    let mut out = Vec::new();
    if len < 2 * SPLIT_SNAP_SAMPLES + 2 {
        return out;
    }
    // Scale-relative prominence: the noise-vs-structure separator.
    let _ = turns; // (kept for future gating experiments)
    let (mut minx, mut miny, mut maxx, mut maxy) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for &(x, y) in smoothed {
        minx = minx.min(x);
        miny = miny.min(y);
        maxx = maxx.max(x);
        maxy = maxy.max(y);
    }
    let diag = ((maxx - minx).powi(2) + (maxy - miny).powi(2)).sqrt();
    let prominence = (diag * EXTREMUM_PROMINENCE_FRAC).max(EXTREMUM_PROMINENCE);
    for axis in 0..2 {
        let coord = |k: usize| -> f64 {
            let p = smoothed[(start + k) % n];
            if axis == 0 { p.0 } else { p.1 }
        };
        // Candidates: derivative sign flips, plateaus collapsed to their
        // midpoint. The scan covers both end splits (samples 0 and
        // `len`) and keeps the same margin at each end, so a reversed
        // contour scans the same samples.
        let mut prev_sign = 0.0f64;
        let mut prev_end = 0usize; // sample index ending the last nonzero diff
        for k in 1..=len {
            let d = coord(k) - coord(k - 1);
            let s = d.signum();
            if s == 0.0 {
                continue;
            }
            if prev_sign != 0.0 && s != prev_sign {
                let candidate = (prev_end + k - 1) / 2;
                if candidate >= EXTREMUM_STANDOFF
                    && candidate + EXTREMUM_STANDOFF <= len
                {
                    let v = coord(candidate);
                    let is_max = prev_sign > 0.0;
                    let recede =
                        |delta: f64| if is_max { delta } else { -delta };
                    let side_ok =
                        |indices: &mut dyn Iterator<Item = usize>| -> bool {
                            for q in indices {
                                let drop = recede(v - coord(q));
                                if drop < -0.05 {
                                    return false; // more extreme point first
                                }
                                if drop >= prominence {
                                    return true;
                                }
                            }
                            // Receded monotonically into the piece
                            // boundary: real even if the scan was cut short.
                            true
                        };
                    if side_ok(&mut (0..candidate).rev())
                        && side_ok(&mut ((candidate + 1)..=len))
                    {
                        // Parabola-fit localization: robust on locally
                        // flat extremes, centered as a designer would.
                        let lo =
                            candidate.saturating_sub(EXTREMUM_REFINE_WINDOW);
                        let hi = (candidate + EXTREMUM_REFINE_WINDOW).min(len);
                        // Clamp clear of the piece ends: refinement must
                        // not push a real extremum into the standoff zone.
                        let lo_clear = lo.max(EXTREMUM_STANDOFF + 1);
                        let hi_clear =
                            hi.min(len.saturating_sub(EXTREMUM_STANDOFF + 1));
                        let refined = parabola_vertex(&|q| coord(q), lo, hi)
                            .map(|s| {
                                (s.round() as usize)
                                    .clamp(lo_clear, hi_clear.max(lo_clear))
                            })
                            .filter(|&s| s >= lo && s <= hi)
                            .unwrap_or(candidate);
                        out.push(Split {
                            idx: (start + refined) % n,
                            kind: if axis == 0 {
                                SplitKind::ExtremumX
                            } else {
                                SplitKind::ExtremumY
                            },
                        });
                    }
                }
            }
            prev_sign = s;
            prev_end = k;
        }
    }
    out
}

/// Inflection points: persistent curvature sign changes.
fn find_inflections(
    turns: &[f64],
    smoothed: &[(f64, f64)],
    start: usize,
    len: usize,
    n: usize,
) -> Vec<(Split, f64)> {
    if len < 2 * INFLECTION_REACH {
        return Vec::new();
    }
    // Smoothed curvature (turn per sample) over the piece.
    let radius = (CURVATURE_SIGMA * 3.0).ceil() as i64;
    let kappa: Vec<f64> = (0..=len)
        .map(|k| {
            let mut s = 0.0;
            let mut wsum = 0.0;
            for q in -radius..=radius {
                let w = (-(q as f64).powi(2)
                    / (2.0 * CURVATURE_SIGMA * CURVATURE_SIGMA))
                    .exp();
                let idx =
                    (start as i64 + k as i64 + q).rem_euclid(n as i64) as usize;
                s += w * turns[idx];
                wsum += w;
            }
            s / wsum
        })
        .collect();
    let threshold = SAMPLE_SPACING / INFLECTION_MAX_RADIUS;
    // Keep the reach scans away from the piece ends: corner-rounding
    // tails carry curvature that would satisfy the reach test for a
    // crossing with no genuine curve behind it.
    let interior_lo = INFLECTION_BOUNDARY_MARGIN.min(len / 4);
    let interior_hi =
        len.saturating_sub(INFLECTION_BOUNDARY_MARGIN.min(len / 4));
    let mut found: Vec<(usize, f64)> = Vec::new();
    let mut k = SPLIT_SNAP_SAMPLES;
    while k + 1 + SPLIT_SNAP_SAMPLES <= len {
        if kappa[k] * kappa[k + 1] < 0.0 {
            let back_start =
                k.saturating_sub(INFLECTION_REACH).max(interior_lo);
            let reach_back = back_start <= k
                && kappa[back_start..=k].iter().any(|&v| {
                    v.abs() >= threshold && v.signum() == kappa[k].signum()
                });
            let fwd_end = (k + 1 + INFLECTION_REACH).min(interior_hi);
            let reach_fwd = k < fwd_end
                && kappa[k + 1..=fwd_end].iter().any(|&v| {
                    v.abs() >= threshold && v.signum() == kappa[k + 1].signum()
                });
            // Tightness alone is fakeable by a small bump; integrated
            // turn is not — each side must accumulate real degrees.
            let min_side = INFLECTION_MIN_SIDE_TURN_DEG.to_radians();
            let net_back: f64 = if back_start <= k {
                kappa[back_start..=k].iter().sum()
            } else {
                0.0
            };
            let net_fwd: f64 = if k < fwd_end {
                kappa[k + 1..=fwd_end].iter().sum()
            } else {
                0.0
            };
            let integrated = net_back.signum() == kappa[k].signum()
                && net_fwd.signum() == kappa[k + 1].signum()
                && net_back.abs() >= min_side
                && net_fwd.abs() >= min_side;
            if reach_back
                && reach_fwd
                && std::env::var("IMG2BEZ_DEBUG_FIT").is_ok()
            {
                eprintln!(
                    "    infl-cand k={k} net_back={:.1}° net_fwd={:.1}° -> {}",
                    net_back.to_degrees(),
                    net_fwd.to_degrees(),
                    if integrated { "KEEP" } else { "drop" }
                );
            }
            if reach_back && reach_fwd && crate::ml::mldata::enabled() {
                // Peak same-sign curvature per side, as a multiple of the
                // reach threshold.
                let peak = |lo: usize, hi: usize, sign: f64| -> f64 {
                    kappa[lo..=hi]
                        .iter()
                        .filter(|v| v.signum() == sign)
                        .fold(0.0f64, |m, v| m.max(v.abs()))
                        / threshold
                };
                crate::ml::mldata::log(
                    "inflection",
                    Some(smoothed[(start + k) % n]),
                    &[
                        ("net_back_deg", net_back.to_degrees()),
                        ("net_fwd_deg", net_fwd.to_degrees()),
                        ("peak_back", peak(back_start, k, kappa[k].signum())),
                        (
                            "peak_fwd",
                            peak(k + 1, fwd_end, kappa[k + 1].signum()),
                        ),
                        ("piece_len", len as f64),
                        ("pos_frac", k as f64 / len.max(1) as f64),
                    ],
                    if integrated { "point" } else { "none" },
                );
            }
            if reach_back && reach_fwd && integrated {
                // The crossing lies between k and k + 1; the sample
                // nearer the zero of the curvature takes it.
                let at = if kappa[k + 1].abs() < kappa[k].abs() {
                    k + 1
                } else {
                    k
                };
                found.push((at, net_back.abs().min(net_fwd.abs())));
            }
        }
        k += 1;
    }
    // Keep the strongest crossings at least INFLECTION_REACH apart, so the
    // choice does not depend on the scan direction.
    let center = super::sample_center(smoothed);
    let pos = |at: usize| smoothed[(start + at) % n];
    found.sort_by(|a, b| {
        super::cmp_by_strength((b.1, pos(b.0)), (a.1, pos(a.0)), center)
    });
    let mut out: Vec<(Split, f64)> = Vec::new();
    let mut taken: Vec<usize> = Vec::new();
    for (at, strength) in found {
        if taken.iter().all(|&t| at.abs_diff(t) > INFLECTION_REACH) {
            taken.push(at);
            out.push((
                Split {
                    idx: (start + at) % n,
                    kind: SplitKind::Inflection,
                },
                strength,
            ));
        }
    }
    out
}

/// Least-squares parabola vertex of f(q) over q in [lo, hi]; used to
/// localize extrema (`find_extrema`) robustly on locally flat curves.
fn parabola_vertex(
    f: &dyn Fn(usize) -> f64,
    lo: usize,
    hi: usize,
) -> Option<f64> {
    let m = hi - lo + 1;
    if m < 5 {
        return None;
    }
    // Fit y = a q^2 + b q + c with q centered for conditioning.
    let mid = (lo + hi) as f64 / 2.0;
    let (mut s0, mut s1, mut s2, mut s3, mut s4) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut t0, mut t1, mut t2) = (0.0, 0.0, 0.0);
    for q in lo..=hi {
        let x = q as f64 - mid;
        let y = f(q);
        let x2 = x * x;
        s0 += 1.0;
        s1 += x;
        s2 += x2;
        s3 += x2 * x;
        s4 += x2 * x2;
        t0 += y;
        t1 += x * y;
        t2 += x2 * y;
    }
    // Solve the 3x3 normal equations via Cramer's rule.
    let det = s4 * (s2 * s0 - s1 * s1) - s3 * (s3 * s0 - s1 * s2)
        + s2 * (s3 * s1 - s2 * s2);
    if det.abs() < 1e-12 {
        return None;
    }
    let a = (t2 * (s2 * s0 - s1 * s1) - s3 * (t1 * s0 - s1 * t0)
        + s2 * (t1 * s1 - s2 * t0))
        / det;
    let b = (s4 * (t1 * s0 - t0 * s1) - t2 * (s3 * s0 - s1 * s2)
        + s2 * (s3 * t0 - s2 * t1))
        / det;
    if a.abs() < 1e-12 {
        return None;
    }
    Some(-b / (2.0 * a) + mid)
}
