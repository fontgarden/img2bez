// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Stage 2: corner and tight-vertex (bracket) detection.

use super::{
    CORNER_CONCENTRATION, CORNER_CUSP_TURN_DEG, CORNER_MIN_TOTAL_TURN_DEG,
    CORNER_SHALLOW_FLANK_MAX_DEG, CORNER_SHALLOW_MIN_TOTAL_TURN_DEG,
    CORNER_WINDOW, Split, SplitKind, cmp_by_strength, cyclic_clusters,
    sample_center,
};

// ── Stage 2: feature detection ───────────────────────────────────────

/// `i - off` on the cyclic contour: sigma-scaled windows can exceed `n`
/// on a small contour and underflow `(i + n - off) % n`, so reduce first.
fn cyc_sub(i: usize, off: usize, n: usize) -> usize {
    (i + n - off % n) % n
}

/// A TIGHT VERTEX is a designed corner's worth of turn packed into a
/// compact arc: the spike passes the central threshold but concentration
/// fails, and the fitter smooths straight through, deflating the shape.
/// References draw ONE point there (turn-weighted apex).
const BRACKET_MIN_TOTAL_TURN_DEG: f64 = 45.0;
const BRACKET_MAX_ZONE_SAMPLES: usize = 140;
const BRACKET_CAND_MERGE_GAP: usize = 12;
/// The zone's effective radius (arc / total turn) must be genuinely
/// tight: a noise spike borrows a bowl's turn but implies a large radius
/// (~30px+), a real dot vertex or counter cusp reads under ~14px.
const BRACKET_MAX_RADIUS_PX: f64 = 18.0;
/// A zone reads as a designed round, not a blurred vertex, when the ink
/// coverage where its flank tangents meet is under this fraction of the
/// coverage a blurred sharp vertex of the same angle leaves there.
const BRACKET_APEX_COVERAGE_FRAC: f64 = 0.5;

/// Detect tight-vertex zones the concentration gate missed and emit one
/// corner split at each zone's turn-weighted apex. Also returns the
/// zones that read as designed rounds, as `(start, end)` sample ranges
/// that include the smoothing tails, which get no corner.
pub(super) fn detect_round_corner_brackets(
    turns: &[f64],
    smoothed: &[(f64, f64)],
    corners: &[usize],
    n: usize,
    corner_deg: f64,
    sigma: f64,
    raster: Option<&crate::pipeline::vectorize::refine::RasterTarget>,
) -> (Vec<Split>, Vec<(usize, usize)>) {
    let central_min = corner_deg.to_radians();
    let c_half = 1usize.max((sigma / 1.2).round() as usize);
    let half = CORNER_WINDOW.max((3.0 * sigma).ceil() as usize);
    let span = |i: usize, h: usize| -> f64 {
        let mut s = 0.0;
        for k in 0..(2 * h + 1) {
            s += turns[cyc_sub(i + k, h, n)];
        }
        s
    };
    let cyc = |a: usize, b: usize| {
        let d = (a + n - b) % n;
        d.min(n - d)
    };
    // Candidates: central spike, near no kept corner.
    let cands: Vec<usize> = (0..n)
        .filter(|&i| {
            span(i, c_half).abs() >= central_min
                && corners.iter().all(|&c| cyc(i, c) > 2 * half)
        })
        .collect();
    if cands.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let debug = std::env::var("IMG2BEZ_DEBUG_CORNERS").is_ok();
    // Convex features turn the same way as the contour's net 360; convex
    // tight vertices are always pointed, concave ones differ by style.
    let net: f64 = turns.iter().sum();
    let mut out = Vec::new();
    let mut rounds = Vec::new();
    for zone in cyclic_clusters(&cands, n, BRACKET_CAND_MERGE_GAP) {
        let start = zone[0];
        let end = zone[zone.len() - 1];
        let zone_len = (end + n - start) % n;
        // Total signed turn across the zone plus its smoothing tails.
        let mut total = 0.0f64;
        let mut k = cyc_sub(start, half, n);
        let steps = zone_len + 2 * half + 1;
        for _ in 0..steps.min(n) {
            total += turns[k];
            k = (k + 1) % n;
        }
        // All spikes must turn the same way as the zone total: wobble
        // alternates, a designed vertex does not.
        let sign_ok = zone
            .iter()
            .all(|&q| span(q, c_half).signum() == total.signum());
        let arc = (zone_len + 2 * half) as f64;
        let r_eff = arc / total.abs().max(1e-9);
        // A notch and a spike are locally identical in turn sequence;
        // the raster tells them apart at the BASE: ink at the chord
        // midpoint means a convex vertex (always pointed), background a
        // white wedge (style-dependent, left smooth).
        let (base_ink, probe_dbg) = {
            // Walls well beyond the arc so the midpoint sits inside the
            // feature, not the apex rounding.
            let woff = 3 * half;
            let (sx, sy) = smoothed[cyc_sub(start, woff, n)];
            let (ex, ey) = smoothed[(end + woff) % n];
            let (cx, cy) = ((sx + ex) / 2.0, (sy + ey) / 2.0);
            match raster {
                Some(rt) => {
                    let cov = rt.coverage(cx, cy);
                    (cov >= 0.5, format!("base=({cx:.0},{cy:.0}) cov={cov:.2}"))
                }
                None => (false, "no-raster".to_string()),
            }
        };
        // A blurred vertex and a designed round both spread their turn
        // over an arc. Any symmetric blur of a sharp vertex with interior
        // angle `a` leaves coverage a / 360 degrees at the point where the
        // flank tangents meet; a designed round leaves that point clear
        // of ink once its radius exceeds the blur. A round also has to
        // be larger than the corner window: the gap g between the apex
        // and an arc of radius r turning by t is r * (1 / cos(t / 2) - 1),
        // and a round under `half` samples cannot be told apart from a
        // smoothed vertex or a small chamfer.
        let apex = raster.and_then(|rt| {
            tangent_apex(smoothed, start, end, half, n).map(|(ax, ay)| {
                let gap = (start..=start + zone_len)
                    .map(|k| {
                        let (x, y) = smoothed[k % n];
                        (x - ax).hypot(y - ay)
                    })
                    .fold(f64::INFINITY, f64::min);
                (rt.coverage(ax, ay), gap)
            })
        });
        let wedge_cov = (std::f64::consts::PI - total.abs()).max(0.0)
            / std::f64::consts::TAU;
        let secant = 1.0 / (total.abs() / 2.0).cos().max(1e-6);
        let rounded = apex.is_some_and(|(cov, gap)| {
            gap / (secant - 1.0).max(1e-6) >= half as f64
                && cov < BRACKET_APEX_COVERAGE_FRAC * wedge_cov
        });
        let tight = zone_len <= BRACKET_MAX_ZONE_SAMPLES
            && total.abs() >= BRACKET_MIN_TOTAL_TURN_DEG.to_radians()
            && sign_ok
            && r_eff <= BRACKET_MAX_RADIUS_PX
            && total.signum() == net.signum()
            && base_ink;
        let qualifies = tight && !rounded;
        if tight && rounded {
            // The round carries its turn over the zone and its smoothing
            // tails, the same span that `total` sums.
            rounds.push((cyc_sub(start, half, n), (end + half) % n));
        }
        if debug {
            let (x, y) = smoothed[(start + zone_len / 2) % n];
            eprintln!(
                "    bracket-zone at ({x:.1},{y:.1}) len={zone_len} total={:.1}° r={:.1}px sign_ok={} {} ink={} apex(cov,gap)={:?} wedge={:.3} -> {}",
                total.to_degrees(),
                r_eff,
                sign_ok,
                probe_dbg,
                base_ink,
                apex,
                wedge_cov,
                if qualifies { "VERTEX" } else { "skip" }
            );
        }
        if qualifies {
            // Turn-weighted apex of the zone.
            let mut acc = 0.0f64;
            let mut wsum = 0.0f64;
            for off in 0..=zone_len {
                let idx = (start + off) % n;
                let w = turns[idx].abs();
                acc += off as f64 * w;
                wsum += w;
            }
            let apex = (start + (acc / wsum.max(1e-9)).round() as usize) % n;
            out.push(Split {
                idx: apex,
                kind: SplitKind::Corner,
            });
            if crate::ml::mldata::enabled() {
                let (x, y) = smoothed[(start + zone_len / 2) % n];
                crate::ml::mldata::log(
                    "bracket",
                    Some((x, y)),
                    &[
                        ("zone_len", zone_len as f64),
                        ("total_deg", total.to_degrees()),
                        ("sigma", sigma),
                    ],
                    "bracket",
                );
            }
        }
    }
    (out, rounds)
}

/// Intersection of the two flank tangents of a turn zone `start..=end`:
/// the incoming tangent runs through the samples `2 * half` and `half`
/// before `start`, the outgoing one through the samples `half` and
/// `2 * half` after `end`. `None` when the flanks are near parallel or
/// the intersection lies behind either flank.
fn tangent_apex(
    smoothed: &[(f64, f64)],
    start: usize,
    end: usize,
    half: usize,
    n: usize,
) -> Option<(f64, f64)> {
    let a0 = smoothed[cyc_sub(start, 2 * half, n)];
    let a1 = smoothed[cyc_sub(start, half, n)];
    let b0 = smoothed[(end + half) % n];
    let b1 = smoothed[(end + 2 * half) % n];
    let d = (a1.0 - a0.0, a1.1 - a0.1);
    let e = (b1.0 - b0.0, b1.1 - b0.1);
    let cross = d.0 * e.1 - d.1 * e.0;
    let norm = (d.0.hypot(d.1) * e.0.hypot(e.1)).max(1e-12);
    if (cross / norm).abs() < 0.05 {
        return None;
    }
    // a1 + t * d = b0 + s * e
    let w = (b0.0 - a1.0, b0.1 - a1.1);
    let t = (w.0 * e.1 - w.1 * e.0) / cross;
    let s = (w.0 * d.1 - w.1 * d.0) / cross;
    if t < 0.0 || s > 0.0 {
        return None;
    }
    Some((a1.0 + t * d.0, a1.1 + t * d.1))
}

/// Count turn spikes ignoring the designed-corner gates: the NOISE probe
/// for adaptive smoothing (a stair-stepped boundary is dense with spikes;
/// real glyphs have a corner every 50+ samples).
///
/// Stair steps turn left and right in equal numbers. When every spike
/// turns the same way the boundary is a small polygon (the chamfered
/// square of a dot), and the count is zero.
pub(super) fn count_turn_spikes(
    turns: &[f64],
    n: usize,
    corner_deg: f64,
) -> usize {
    let central_min = corner_deg.to_radians();
    // Count clusters, with a tight merge gap so wobble noise counts each
    // spike and drives escalation.
    const SPIKE_MERGE_GAP: usize = 2;
    let mut clusters = 0usize;
    let mut last: Option<usize> = None;
    let mut first: Option<usize> = None;
    let mut left = false;
    let mut right = false;
    for i in 0..n {
        let c = turns[(i + n - 1) % n] + turns[i] + turns[(i + 1) % n];
        if c.abs() < central_min {
            continue;
        }
        left |= c > 0.0;
        right |= c < 0.0;
        if first.is_none() {
            first = Some(i);
        }
        if match last {
            Some(l) => i - l > SPIKE_MERGE_GAP,
            None => true,
        } {
            clusters += 1;
        }
        last = Some(i);
    }
    // Cyclic wrap: the first and last clusters may be the same feature.
    if clusters >= 2
        && let (Some(f), Some(l)) = (first, last)
        && (f + n - l) % n <= 2
    {
        clusters -= 1;
    }
    if !(left && right) {
        return 0;
    }
    clusters
}

/// Detect corners: central turn over threshold, window turn at a
/// designed-corner angle, central turn dominating the window; one vertex
/// per cluster by non-max suppression within `suppression` samples. The
/// window widens with sigma so heavier smoothing still collects the full
/// turn.
pub(super) fn detect_corners(
    turns: &[f64],
    smoothed: &[(f64, f64)],
    head: crate::ml::heads::Head,
    corner_deg: f64,
    sigma: f64,
    corner_smear: bool,
    suppression: usize,
) -> Vec<usize> {
    let n = turns.len();
    let central_min = corner_deg.to_radians();
    let total_min = CORNER_MIN_TOTAL_TURN_DEG.to_radians();
    // Sigma-scaled spans make the concentration test scale-invariant: a
    // smoothed corner keeps ~68% of its turn within ±sigma, a smooth
    // arc's central share stays near 1/3 at every sigma.
    let c_half = 1usize.max((sigma / 1.2).round() as usize);
    let half = CORNER_WINDOW.max((3.0 * sigma).ceil() as usize);
    let span = |i: usize, h: usize| -> f64 {
        let mut s = 0.0;
        for k in 0..(2 * h + 1) {
            s += turns[cyc_sub(i + k, h, n)];
        }
        s
    };
    let central = |i: usize| -> f64 { span(i, c_half) };
    let window = |i: usize| -> f64 { span(i, half) };
    // Signed turn of the outer band on each side of the window: quiet
    // (near-zero) flanks mean the break sits between straights.
    let flank = |i: usize, back: bool| -> f64 {
        (half + 1..=2 * half)
            .map(|q| {
                let idx = if back { cyc_sub(i, q, n) } else { (i + q) % n };
                turns[idx]
            })
            .sum::<f64>()
    };
    let debug = std::env::var("IMG2BEZ_DEBUG_CORNERS").is_ok();
    // Learned SITE head: scores each curvature zone against five classes
    // (corner / corner2 / bracket / point / smooth); corner+corner2 emit
    // Corner splits, point defers to the procedural gate, bracket flows
    // through the bracket pass. One row per zone, apex = largest central
    // turn, mirroring the trainer.
    if head == crate::ml::heads::Head::Site {
        let mut cands: Vec<(usize, f64, f64)> = Vec::new();
        for i in 0..n {
            let c = central(i);
            if c.abs() >= central_min {
                cands.push((i, c, window(i)));
            }
        }
        let mut out: Vec<usize> = Vec::new();
        if cands.is_empty() {
            return out;
        }
        // Cluster candidates whose sample indices sit within the corner
        // window of their predecessor (cyclic wrap handled at the end).
        let mut zones: Vec<Vec<(usize, f64, f64)>> = vec![vec![cands[0]]];
        for &cd in &cands[1..] {
            let last = zones.last().unwrap().last().unwrap().0;
            if cd.0 - last <= CORNER_WINDOW {
                zones.last_mut().unwrap().push(cd);
            } else {
                zones.push(vec![cd]);
            }
        }
        if zones.len() >= 2 {
            let first_i = zones[0][0].0;
            let last_i = zones.last().unwrap().last().unwrap().0;
            if (first_i + n - last_i) % n <= CORNER_WINDOW {
                let first = zones.remove(0);
                zones.last_mut().unwrap().extend(first);
            }
        }
        for zone in &zones {
            let quiet = CORNER_SHALLOW_FLANK_MAX_DEG.to_radians();
            let mut span: f64 = 0.0;
            for a in zone {
                for b in zone {
                    let (ax, ay) = smoothed[a.0];
                    let (bx, by) = smoothed[b.0];
                    span = span
                        .max(((ax - bx).powi(2) + (ay - by).powi(2)).sqrt());
                }
            }
            let any_cusp = corner_smear
                && zone
                    .iter()
                    .any(|z| z.2.abs() >= CORNER_CUSP_TURN_DEG.to_radians());
            let any_shallow = zone.iter().any(|z| {
                z.2.abs() >= CORNER_SHALLOW_MIN_TOTAL_TURN_DEG.to_radians()
                    && flank(z.0, true).abs() <= quiet
                    && flank(z.0, false).abs() <= quiet
            });
            let feats = [
                zone.len() as f64,
                zone.iter()
                    .map(|z| z.1.abs())
                    .fold(0.0, f64::max)
                    .to_degrees(),
                zone.iter()
                    .map(|z| z.2.abs())
                    .fold(0.0, f64::max)
                    .to_degrees(),
                zone.iter()
                    .map(|z| z.1.abs() / z.2.abs().max(1e-9))
                    .fold(0.0, f64::max),
                span,
                sigma,
                if corner_smear { 1.0 } else { 0.0 },
                if any_cusp { 1.0 } else { 0.0 },
                if any_shallow { 1.0 } else { 0.0 },
            ];
            let scores = crate::ml::heads::site_scores(&feats);
            if debug {
                eprintln!(
                    "    site-zone at ({:.1},{:.1}) feats={:?} scores={:?}",
                    smoothed[zone[0].0].0, smoothed[zone[0].0].1, feats, scores
                );
            }
            let best = (0..5).max_by(|&a, &b| scores[a].total_cmp(&scores[b]));
            match best {
                Some(0) => {
                    let apex = zone
                        .iter()
                        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                        .unwrap()
                        .0;
                    out.push(apex);
                }
                Some(1) => {
                    // corner2: a designed corner PAIR in one zone. Place
                    // at the two strongest turn apexes (geometric
                    // extremes sit past their corners and get merged
                    // away); a one-bump zone falls back to one apex.
                    let apex1 = *zone
                        .iter()
                        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                        .unwrap();
                    let (ax, ay) = smoothed[apex1.0];
                    let min_d2 = (span * 0.4).powi(2);
                    let apex2 = zone
                        .iter()
                        .filter(|z| {
                            let (zx, zy) = smoothed[z.0];
                            (zx - ax).powi(2) + (zy - ay).powi(2) >= min_d2
                        })
                        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()));
                    out.push(apex1.0);
                    if let Some(a2) = apex2
                        && a2.0 != apex1.0
                    {
                        out.push(a2.0);
                    }
                }
                Some(3) => {
                    // point: structure, just not a corner. The head has
                    // no smooth-split channel and emitting nothing
                    // deletes the structure, so defer to the procedural
                    // gate; downstream smoothing classifies it.
                    let quiet = CORNER_SHALLOW_FLANK_MAX_DEG.to_radians();
                    let apex = zone
                        .iter()
                        .filter(|z| {
                            let shallow_designed = z.2.abs()
                                >= CORNER_SHALLOW_MIN_TOTAL_TURN_DEG
                                    .to_radians()
                                && flank(z.0, true).abs() <= quiet
                                && flank(z.0, false).abs() <= quiet;
                            let cusp = corner_smear
                                && z.2.abs()
                                    >= CORNER_CUSP_TURN_DEG.to_radians();
                            (z.2.abs() >= total_min || shallow_designed)
                                && (cusp
                                    || z.1.abs()
                                        >= CORNER_CONCENTRATION * z.2.abs())
                        })
                        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()));
                    if let Some(a) = apex {
                        out.push(a.0);
                    }
                }
                _ => {}
            }
        }
        out.sort_unstable();
        return out;
    }

    let mut candidates: Vec<usize> = (0..n)
        .filter(|&i| {
            let c = central(i);
            let w = window(i);
            let cusp = corner_smear
                && w.abs() >= CORNER_CUSP_TURN_DEG.to_radians();
            let quiet = CORNER_SHALLOW_FLANK_MAX_DEG.to_radians();
            let shallow_designed = w.abs()
                >= CORNER_SHALLOW_MIN_TOTAL_TURN_DEG.to_radians()
                && flank(i, true).abs() <= quiet
                && flank(i, false).abs() <= quiet;
            let pass = if head == crate::ml::heads::Head::Corner {
                // The head only saw candidates above the minimal central
                // turn in training, so the procedural floor stays.
                c.abs() >= central_min
                    && crate::ml::heads::corner_score(&[
                        c.to_degrees().abs(),
                        w.to_degrees().abs(),
                        c.abs() / w.abs().max(1e-9),
                        sigma,
                        if corner_smear { 1.0 } else { 0.0 },
                        if cusp { 1.0 } else { 0.0 },
                        if shallow_designed { 1.0 } else { 0.0 },
                    ]) >= 0.0
            } else {
                c.abs() >= central_min
                    && (w.abs() >= total_min || shallow_designed)
                    && (cusp || c.abs() >= CORNER_CONCENTRATION * w.abs())
            };
            if debug && c.abs() >= central_min {
                eprintln!(
                    "    corner-cand i={i} central={:.1}° window={:.1}° conc={:.2} -> {}",
                    c.to_degrees(),
                    w.to_degrees(),
                    c.abs() / w.abs().max(1e-9),
                    if pass { "PASS" } else { "fail" }
                );
            }
            if crate::ml::mldata::enabled() && c.abs() >= central_min {
                crate::ml::mldata::log(
                    "corner",
                    Some(smoothed[i]),
                    &[
                        ("central_deg", c.to_degrees()),
                        ("window_deg", w.to_degrees()),
                        ("conc", c.abs() / w.abs().max(1e-9)),
                        ("sigma", sigma),
                        ("smear", if corner_smear { 1.0 } else { 0.0 }),
                        ("cusp", if cusp { 1.0 } else { 0.0 }),
                        (
                            "shallow_flanked",
                            if shallow_designed { 1.0 } else { 0.0 },
                        ),
                    ],
                    if pass { "corner" } else { "smooth" },
                );
            }
            pass
        })
        .collect();
    // Non-max suppression: within each cluster of nearby candidates keep
    // the sharpest vertex.
    candidates.sort_unstable();
    let center = sample_center(smoothed);
    let mut keep: Vec<usize> = cyclic_clusters(&candidates, n, suppression)
        .into_iter()
        .filter_map(|cluster| {
            cluster.into_iter().max_by(|&a, &b| {
                cmp_by_strength(
                    (turns[a].abs(), smoothed[a]),
                    (turns[b].abs(), smoothed[b]),
                    center,
                )
            })
        })
        .collect();
    keep.sort_unstable();
    keep
}

/// A short axis-aligned plateau at a corner, with two distinct, steep
/// flanks that retreat to the same side. Work on the unsmoothed contour:
/// even a one-pixel Gaussian can erase the plateau between its corners.
pub(super) fn short_axis_cap(
    boundary: &[(f64, f64)],
    corner: usize,
) -> Option<[(usize, super::reconstruct::CornerFit); 2]> {
    use super::reconstruct::CornerFit;
    use kurbo::{Point, Vec2};
    let n = boundary.len();
    // An end model needs six samples of flank on each side. Avoid
    // revisiting a flank from the other side on tiny closed contours.
    if n <= 2 * (super::SPLIT_SNAP_SAMPLES + 6) {
        return None;
    }
    let idx = |d: isize| (corner as isize + d).rem_euclid(n as isize) as usize;
    for vertical in [false, true] {
        let at = |d| {
            let (x, y) = boundary[idx(d)];
            if vertical {
                Point::new(y, x)
            } else {
                Point::new(x, y)
            }
        };
        // The smoothed turn peak lies inside the cap or at most one
        // sample outside. Search back by the corner detection window.
        for a in -(CORNER_WINDOW as isize)..=1 {
            // Require two full sample intervals at nearly constant height.
            // The iso-crossings of a clean AA edge agree to a small
            // fraction of a pixel. Larger departures suggest a round.
            const LEVEL_TOLERANCE: f64 = 0.04;
            let level = at(a).y;
            if (at(a - 1).y - level).abs() <= LEVEL_TOLERANCE {
                continue;
            }
            let mut b = a;
            while b - a < super::SPLIT_SNAP_SAMPLES as isize
                && (at(b + 1).y - level).abs() <= LEVEL_TOLERANCE
            {
                b += 1;
            }
            if !(2..super::SPLIT_SNAP_SAMPLES as isize).contains(&(b - a))
                || b < -1
            {
                continue;
            }
            let level = (level + at(b).y) * 0.5;
            let end = |k: isize, step: isize| {
                // Start two samples outside the plateau to clear the
                // antialiased join and measure four pixels of flank.
                let inner = at(k + 2 * step);
                let outer = at(k + 6 * step);
                let flank = outer - inner;
                if flank.hypot() <= f64::EPSILON {
                    return None;
                }
                let flank = flank.normalize();
                // A shallow flank could be the crown of a smooth arc.
                if flank.y.abs() < 0.65 {
                    return None;
                }
                let point = inner + flank * ((level - inner.y) / flank.y);
                let distance = (point - at(k)).hypot();
                // The intersection must fall within the two-sample
                // transition, and the adjacent sample must already
                // have departed from the plateau in that direction.
                if distance > 1.9 || (at(k + step).y - level) * flank.y < 0.09 {
                    return None;
                }
                let i = if (point - at(k + step)).hypot() < distance {
                    idx(k + step)
                } else {
                    idx(k)
                };
                Some((i, point, flank))
            };
            let (Some((i, p, u)), Some((j, q, v))) = (end(a, -1), end(b, 1))
            else {
                continue;
            };
            if u.y * v.y <= 0.0 || (q.x - p.x) * (at(b).x - at(a).x) <= 0.0 {
                continue;
            }
            let world =
                |d: Vec2| if vertical { Vec2::new(d.y, d.x) } else { d };
            // Both intersections lie on the fitted level, and the signed
            // x-length passed the orientation check above.
            let line = world(Vec2::new((q.x - p.x).signum(), 0.0));
            return Some([
                (
                    i,
                    CornerFit {
                        point: world(p.to_vec2()).to_point(),
                        arriving: Some(world(-u)),
                        leaving: Some(line),
                    },
                ),
                (
                    j,
                    CornerFit {
                        point: world(q.to_vec2()).to_point(),
                        arriving: Some(line),
                        leaving: Some(world(v)),
                    },
                ),
            ]);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::{PlanOutcome, SplitKind, plan_contour};
    use crate::pipeline::vectorize::refine::RasterTarget;
    use crate::pipeline::vectorize::subpixel::extract_iso_contours;
    use image::{GrayImage, Luma};

    const W: u32 = 360;
    const H: u32 = 240;
    /// Tip of the test triangle, y-down image coordinates.
    const TIP: (f64, f64) = (60.0, 120.0);

    /// Signed distance to a triangle with its tip at `TIP`, an interior
    /// angle of 50 degrees there, and a vertical base at x = 300;
    /// negative inside.
    fn triangle_distance(x: f64, y: f64) -> f64 {
        let half = 25f64.to_radians();
        let reach = 240.0;
        let verts = [
            TIP,
            (TIP.0 + reach, TIP.1 - reach * half.tan()),
            (TIP.0 + reach, TIP.1 + reach * half.tan()),
        ];
        let mut d = f64::INFINITY;
        let mut inside = true;
        for k in 0..3 {
            let (ax, ay) = verts[k];
            let (bx, by) = verts[(k + 1) % 3];
            let (ex, ey) = (bx - ax, by - ay);
            let (px, py) = (x - ax, y - ay);
            let t = ((px * ex + py * ey) / (ex * ex + ey * ey)).clamp(0.0, 1.0);
            d = d.min((px - t * ex).hypot(py - t * ey));
            // Vertices run clockwise on screen: interior on the right.
            if ex * py - ey * px < 0.0 {
                inside = false;
            }
        }
        if inside { -d } else { d }
    }

    /// Render ink where `inside(x, y)` with 4x4 supersampled coverage.
    fn render(inside: impl Fn(f64, f64) -> bool) -> GrayImage {
        GrayImage::from_fn(W, H, |x, y| {
            let mut ink = 0u32;
            for sy in 0..4 {
                for sx in 0..4 {
                    let px = x as f64 + (sx as f64 + 0.5) / 4.0;
                    let py = y as f64 + (sy as f64 + 0.5) / 4.0;
                    if inside(px, py) {
                        ink += 1;
                    }
                }
            }
            Luma([255 - (ink * 255 / 16) as u8])
        })
    }

    /// Corner splits of the planned contour within `radius` px of `TIP`.
    fn corners_near_tip(img: &GrayImage, radius: f64) -> usize {
        let raster = RasterTarget::new(img, false, 1.0);
        let contours = extract_iso_contours(img, 127, false, 4.0);
        assert_eq!(contours.len(), 1);
        let PlanOutcome::Plan(plan) = plan_contour(
            &contours[0],
            &crate::TraceOptions::default(),
            Some(&raster),
            raster.edge_softness(&contours),
        ) else {
            panic!("triangle should produce a structure plan");
        };
        // Contour samples are y-up.
        let tip = (TIP.0, H as f64 - TIP.1);
        plan.splits
            .iter()
            .filter(|s| matches!(s.kind, SplitKind::Corner))
            .filter(|s| {
                let (x, y) = plan.smoothed[s.idx];
                (x - tip.0).hypot(y - tip.1) <= radius
            })
            .count()
    }

    #[test]
    fn short_flat_between_curved_flanks_survives_planning() {
        for vertical in [false, true] {
            let img = render(|x, y| {
                let (x, y) = if vertical { (y, x) } else { (x, y) };
                let depth = y - 60.2;
                // The slopes and curvature differ on the two flanks.
                (0.0..=65.0).contains(&depth)
                    && x >= 120.3 - 0.65 * depth - 0.009 * depth * depth
                    && x <= 124.5 + 0.25 * depth - 0.007 * depth * depth
            });
            let raster = RasterTarget::new(&img, false, 1.0);
            let contours = extract_iso_contours(&img, 127, false, 4.0);
            let PlanOutcome::Plan(plan) = plan_contour(
                &contours[0],
                &crate::TraceOptions::default(),
                Some(&raster),
                raster.edge_softness(&contours),
            ) else {
                panic!("the capped shape should have a plan")
            };
            let fits = super::super::plan_corner_fits(&plan);
            let has_cap = plan.line_sections.iter().any(|(a, b)| {
                let endpoint = |idx| {
                    plan.splits
                        .iter()
                        .position(|s| s.idx == idx)
                        .and_then(|i| fits[i])
                        .map(|f| f.point)
                };
                let (Some(p), Some(q)) = (endpoint(*a), endpoint(*b)) else {
                    return false;
                };
                let expected = |along| {
                    if vertical {
                        kurbo::Point::new(60.2, H as f64 - along)
                    } else {
                        kurbo::Point::new(along, H as f64 - 60.2)
                    }
                };
                let close =
                    |v: kurbo::Point, w: kurbo::Point| v.distance(w) < 0.6;
                (close(p, expected(120.3)) && close(q, expected(124.5)))
                    || (close(q, expected(120.3)) && close(p, expected(124.5)))
            });
            assert!(has_cap, "missing reconstructed cap (vertical={vertical})");
        }
    }

    #[test]
    fn rounded_acute_tip_keeps_no_vertex() {
        // A 10 px round on a 50 degree tip: the flank tangents meet about
        // 14 px outside the ink, so the design is a round, not a vertex.
        let img = render(|x, y| triangle_distance(x, y) <= 10.0);
        assert_eq!(corners_near_tip(&img, 30.0), 0);
    }

    #[test]
    fn small_round_under_corner_window_keeps_vertex() {
        // A 3 px round is smaller than the corner window: it reads as a
        // softened vertex, as a small chamfer does.
        let img = render(|x, y| triangle_distance(x, y) <= 3.0);
        assert!(corners_near_tip(&img, 12.0) >= 1);
    }

    #[test]
    fn sharp_acute_tip_keeps_vertex() {
        let img = render(|x, y| triangle_distance(x, y) <= 0.0);
        assert_eq!(corners_near_tip(&img, 10.0), 1);
    }

    #[test]
    fn blurred_sharp_acute_tip_keeps_vertex() {
        // Blur spreads the turn of a sharp tip over a round-like arc, but
        // the tip keeps ink coverage where its flank tangents meet.
        let img = render(|x, y| triangle_distance(x, y) <= 0.0);
        let img = image::imageops::blur(&img, 3.0);
        assert!(corners_near_tip(&img, 12.0) >= 1);
    }
}
