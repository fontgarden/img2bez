// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Stage 2: straight-run detection and its anchoring filters.

use super::{
    ARC_FLAT_FLANK_WINDOW, ARC_FLAT_MAX_CHORD_FRAC, ARC_FLAT_MAX_FLANK_DEG,
    ARC_FLAT_MIN_FLANK_DEG, CORNER_FLAT_DEV_FLOOR, RUN_AXIS_MAX_DEG,
    RUN_EXTEND_MAX_SAMPLES, SPLIT_SNAP_SAMPLES, STRAIGHT_DEV_FLOOR,
    STRAIGHT_DEV_SLOPE, STRAIGHT_MIN_CHORD, STRAIGHT_MIN_CHORD_AT_CORNER,
    chord_deviation, dist,
};

/// Arc-chain veto: a gentle sweep passes the straightness envelope in
/// pieces, yielding a polyline of "straight" runs stepping same-sign a
/// few degrees per join — one continuous curve that kinks at every join.
/// Real straights meet neighbors through corners (corner-sized steps) and
/// wobble-fragmented straights step with alternating signs; so a chain of
/// MIN_RUNS+ nearby runs whose steps never oppose and accumulate real
/// turn is dropped whole. Steps below NEUTRAL neither set nor break the
/// chain's direction.
const ARC_CHAIN_MAX_STEP_DEG: f64 = 15.0;
const ARC_CHAIN_NEUTRAL_STEP_DEG: f64 = 1.5;
const ARC_CHAIN_MIN_TOTAL_DEG: f64 = 2.5;
const ARC_CHAIN_MIN_RUNS: usize = 3;

/// Drop chains of detected runs that together trace one continuous curve.
pub(super) fn drop_arc_chain_runs(
    runs: Vec<(usize, usize)>,
    smoothed: &[(f64, f64)],
    turns: &[f64],
    n: usize,
) -> Vec<(usize, usize)> {
    let _ = turns; // kept for future gating experiments, like line_anchor's
    let m = runs.len();
    if m < ARC_CHAIN_MIN_RUNS {
        return runs;
    }
    let dir = |r: (usize, usize)| -> f64 {
        let (ax, ay) = smoothed[r.0];
        let (bx, by) = smoothed[r.1];
        (by - ay).atan2(bx - ax)
    };
    let len = |r: (usize, usize)| (r.1 + n - r.0) % n;
    let gap = |a: (usize, usize), b: (usize, usize)| (b.0 + n - a.1) % n;
    // Signed join step to the next run; None when not chainable.
    let step: Vec<Option<f64>> = (0..m)
        .map(|i| {
            let a = runs[i];
            let b = runs[(i + 1) % m];
            let mut d = dir(b) - dir(a);
            while d > std::f64::consts::PI {
                d -= 2.0 * std::f64::consts::PI;
            }
            while d < -std::f64::consts::PI {
                d += 2.0 * std::f64::consts::PI;
            }
            let close = gap(a, b) <= (len(a).min(len(b)) * 3) / 2;
            (close && d.abs() <= ARC_CHAIN_MAX_STEP_DEG.to_radians())
                .then_some(d)
        })
        .collect();
    let neutral = ARC_CHAIN_NEUTRAL_STEP_DEG.to_radians();
    let dbg = std::env::var("IMG2BEZ_DEBUG_ARCCHAIN").is_ok();
    let mut drop = vec![false; m];
    let mut i = 0usize;
    while i < m {
        if step[i].is_none() {
            i += 1;
            continue;
        }
        // Grow a chain from run i: steps may be neutral or share one sign.
        let mut sign = 0.0f64;
        let mut total = 0.0f64;
        let mut count = 1usize; // runs in chain
        let mut j = i;
        while count <= m {
            let Some(d) = step[j % m] else { break };
            if d.abs() >= neutral {
                if sign != 0.0 && d.signum() != sign {
                    break;
                }
                sign = d.signum();
            }
            total += d;
            count += 1;
            j += 1;
        }
        let qualifies = count >= ARC_CHAIN_MIN_RUNS
            && total.abs() >= ARC_CHAIN_MIN_TOTAL_DEG.to_radians();
        if dbg && count >= 2 {
            eprintln!(
                "    arc-chain {} runs from sample {}: total={:.1}° -> {}",
                count,
                runs[i].0,
                total.to_degrees(),
                if qualifies { "DROP" } else { "keep" }
            );
        }
        if crate::ml::mldata::enabled() && count >= 2 {
            for k in i..i + count {
                let r = runs[k % m];
                let mid = smoothed[(r.0 + len(r) / 2) % n];
                crate::ml::mldata::log(
                    "line_arcchain",
                    Some(mid),
                    &[
                        ("run_len", len(r) as f64),
                        ("chain_runs", count as f64),
                        ("chain_total_deg", total.to_degrees()),
                        (
                            "own_step_deg",
                            step[k % m].map(|d| d.to_degrees()).unwrap_or(0.0),
                        ),
                    ],
                    if qualifies { "drop" } else { "keep" },
                );
            }
        }
        if qualifies {
            for k in i..i + count {
                drop[k % m] = true;
            }
        }
        // Run j ended this chain. It can also start the next chain, for
        // example when the arc direction reverses at j.
        i = j.max(i + 1);
    }
    runs.into_iter()
        .enumerate()
        .filter(|(k, _)| !drop[*k])
        .map(|(_, r)| r)
        .collect()
}

/// Detect maximal straight runs (cyclic (start, end) sample indices):
/// spans whose chord deviation stays under the linear envelope. Runs
/// never start inside a corner's rounding zone; accepted runs extend with
/// a relaxed floor only if the extension reaches a corner; diagonal runs
/// are kept only when anchored (`keep_anchored_runs`).
///
/// Growth is greedy along the travel direction, so one scan finds each
/// run's far end where the straightness breaks and its near end wherever
/// the scan happened to start. The scan runs in both directions. Each scan
/// passes the filters that were designed for one greedy scan (anchoring,
/// then the arc-chain veto, which reads that scan's segmentation); a
/// straight is kept only where the two filtered scans agree
/// (`consensus_runs`), so the result does not depend on the travel
/// direction and a run that one scan's segmentation lets through and the
/// other's rejects is not added.
pub(super) fn detect_straight_runs(
    smoothed: &[(f64, f64)],
    turns: &[f64],
    corners: &[usize],
    n: usize,
) -> Vec<(usize, usize)> {
    let filtered = |runs: Vec<(usize, usize)>,
                    smoothed: &[(f64, f64)],
                    turns: &[f64],
                    corners: &[usize]| {
        let runs = keep_anchored_runs(runs, smoothed, turns, corners, n);
        drop_arc_chain_runs(runs, smoothed, turns, n)
    };
    let forward = filtered(
        scan_runs(smoothed, turns, corners, n),
        smoothed,
        turns,
        corners,
    );
    let rev = |i: usize| n - 1 - i;
    let r_smoothed: Vec<(f64, f64)> = smoothed.iter().rev().copied().collect();
    let r_turns: Vec<f64> = turns.iter().rev().map(|t| -t).collect();
    let mut r_corners: Vec<usize> = corners.iter().map(|&c| rev(c)).collect();
    r_corners.sort_unstable();
    let backward: Vec<(usize, usize)> = filtered(
        scan_runs(&r_smoothed, &r_turns, &r_corners, n),
        &r_smoothed,
        &r_turns,
        &r_corners,
    )
    .into_iter()
    .map(|(a, b)| (rev(b), rev(a)))
    .collect();
    let runs = consensus_runs(&forward, &backward, turns, smoothed, corners, n);
    keep_anchored_runs(runs, smoothed, turns, corners, n)
}

/// Distance of a point from the least-squares line of `points`.
fn line_distance(points: &[(f64, f64)]) -> impl Fn((f64, f64)) -> f64 {
    let k = points.len().max(1) as f64;
    let cx = points.iter().map(|p| p.0).sum::<f64>() / k;
    let cy = points.iter().map(|p| p.1).sum::<f64>() / k;
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    for p in points {
        let (dx, dy) = (p.0 - cx, p.1 - cy);
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    let angle = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let (ux, uy) = (angle.cos(), angle.sin());
    move |p| ((p.0 - cx) * uy - (p.1 - cy) * ux).abs()
}

/// Combine the runs of the forward and the backward scan. A forward and
/// a backward run that overlap by at least half of the shorter one find
/// the same straight. Growth reaches past the true end of a straight
/// within the loose envelope of a long run, so each scan's far end
/// overshoots into the next round and its near end falls short. A group
/// keeps the core that both scans cover and extends it toward their union
/// while the samples stay near the core's line; a group without such a
/// core ends midway between the two scans' ends. A run that the other
/// scan did not find is dropped: the two scans differ only in where the
/// greedy growth starts and stops, so a straight that only one of them
/// finds is an artifact of that scan's segmentation. Where two of the
/// resulting runs still overlap, they are cut at the sample of largest
/// turn inside the overlap, and a run inside another is dropped. Every
/// step treats the two scans alike.
fn consensus_runs(
    forward: &[(usize, usize)],
    backward: &[(usize, usize)],
    turns: &[f64],
    smoothed: &[(f64, f64)],
    corners: &[usize],
    n: usize,
) -> Vec<(usize, usize)> {
    let near_corner = |i: usize| {
        corners.iter().any(|&c| {
            let d = (i + n - c) % n;
            d.min(n - d) <= SPLIT_SNAP_SAMPLES
        })
    };
    let len = |r: (usize, usize)| (r.1 + n - r.0) % n;
    // Sample steps of `b` that lie inside `a`.
    let overlap = |a: (usize, usize), b: (usize, usize)| -> usize {
        (0..len(b))
            .filter(|&q| ((b.0 + q) % n + n - a.0) % n < len(a))
            .count()
    };
    let runs: Vec<(usize, usize)> =
        forward.iter().chain(backward).copied().collect();
    let nf = forward.len();
    // Union-find over the pairs that find the same straight.
    let mut group: Vec<usize> = (0..runs.len()).collect();
    fn root(g: &mut [usize], i: usize) -> usize {
        let mut r = i;
        while g[r] != r {
            r = g[r];
        }
        g[i] = r;
        r
    }
    for f in 0..nf {
        for b in nf..runs.len() {
            let shorter = len(runs[f]).min(len(runs[b]));
            if 2 * overlap(runs[f], runs[b]) >= shorter.max(1) {
                let (rf, rb) = (root(&mut group, f), root(&mut group, b));
                group[rf] = rb;
            }
        }
    }
    // Each group spans from the start that no other member covers to the
    // end that no other member covers. Where both scans found the
    // straight, it keeps only the samples that both scans cover: growth
    // runs on past the true end of a straight within the loose envelope
    // of a long run, so the far end of each scan overshoots into the next
    // round, and the near ends of the other scan do not.
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for g in 0..runs.len() {
        let ids: Vec<usize> = (0..runs.len())
            .filter(|&i| root(&mut group, i) == g)
            .collect();
        let members: Vec<(usize, usize)> =
            ids.iter().map(|&i| runs[i]).collect();
        if members.is_empty() {
            continue;
        }
        // Sample `p` lies strictly inside another member than `me`.
        let covered_by_other = |p: usize, me: usize| {
            members.iter().enumerate().any(|(k, &m)| {
                let r = (p + n - m.0) % n;
                k != me && r > 0 && r < len(m)
            })
        };
        let start = members
            .iter()
            .enumerate()
            .find(|&(k, m)| !covered_by_other(m.0, k))
            .map(|(_, m)| m.0)
            .unwrap_or(members[0].0);
        let end = members
            .iter()
            .enumerate()
            .find(|&(k, m)| !covered_by_other(m.1, k))
            .map(|(_, m)| m.1)
            .unwrap_or(members[0].1);
        // Cover of one scan, as offsets from the group start.
        let cover = |fwd: bool| -> Option<(usize, usize)> {
            ids.iter()
                .filter(|&&i| (i < nf) == fwd)
                .map(|&i| {
                    let a = (runs[i].0 + n - start) % n;
                    (a, a + len(runs[i]))
                })
                .reduce(|x, y| (x.0.min(y.0), x.1.max(y.1)))
        };
        // A straight that only one scan found is dropped (see above).
        let (Some(f), Some(b)) = (cover(true), cover(false)) else {
            continue;
        };
        // Each end lies midway between the two scans' ends there:
        // the far end of one scan and the near end of the other.
        // Of two middle samples, the one of larger turn.
        let center = super::sample_center(smoothed);
        let mid = |x: usize, y: usize| -> usize {
            let (a, b) = ((x + y) / 2, (x + y).div_ceil(2));
            let (pa, pb) = ((start + a) % n, (start + b) % n);
            match super::cmp_by_strength(
                (turns[pa].abs(), smoothed[pa]),
                (turns[pb].abs(), smoothed[pb]),
                center,
            ) {
                std::cmp::Ordering::Less => b,
                _ => a,
            }
        };
        let (mut lo, mut hi) = (f.0.max(b.0), f.1.min(b.1));
        if lo + 2 > hi {
            (lo, hi) = (mid(f.0, b.0), mid(f.1, b.1));
        } else {
            // The core both scans cover, extended toward the union
            // while the samples stay near the core's least-squares
            // line: within the run floor plus the envelope slope
            // times the extension length. The scans measured the
            // envelope of the whole chord, which lets a long run
            // reach far into the next round.
            let total = len((start, end));
            let at = |off: usize| smoothed[(start + off) % n];
            let core: Vec<(f64, f64)> = (lo..=hi).map(at).collect();
            let off_line = line_distance(&core);
            let floor = |off: usize, from: usize| {
                let base = if near_corner((start + off) % n) {
                    CORNER_FLAT_DEV_FLOOR
                } else {
                    STRAIGHT_DEV_FLOOR
                };
                base + dist(at(off), at(from)) * STRAIGHT_DEV_SLOPE
            };
            let (core_lo, core_hi) = (lo, hi);
            while lo > 0 && off_line(at(lo - 1)) <= floor(lo - 1, core_lo) {
                lo -= 1;
            }
            while hi < total && off_line(at(hi + 1)) <= floor(hi + 1, core_hi) {
                hi += 1;
            }
        }
        if lo < hi {
            merged.push(((start + lo) % n, (start + hi) % n));
        }
    }
    merged.sort_unstable();
    merged.dedup();
    // Drop a run inside another. Neighbors that overlap, or that leave a
    // gap the plan's endpoint snap (SPLIT_SNAP_SAMPLES) closes anyway,
    // meet at the sharpest sample between their ends: the snap would
    // otherwise keep whichever end it met first, which depends on the
    // travel direction.
    let inside = |a: (usize, usize), b: (usize, usize)| {
        a != b
            && (a.0 + n - b.0) % n <= len(b)
            && (a.0 + n - b.0) % n + len(a) <= len(b)
    };
    let all = merged.clone();
    merged.retain(|&a| !all.iter().any(|&b| inside(a, b)));
    let center = super::sample_center(smoothed);
    let m = merged.len();
    if m >= 2 {
        for k in 0..m {
            let next = (k + 1) % m;
            let (a, b) = (merged[k], merged[next]);
            let ov = (a.1 + n - b.0) % n;
            let gap = (b.0 + n - a.1) % n;
            let (from, span) = if ov > 0 && ov < len(b).min(len(a)) {
                (b.0, ov)
            } else if gap > 0 && gap <= SPLIT_SNAP_SAMPLES {
                (a.1, gap)
            } else {
                continue;
            };
            let cut = (0..=span)
                .map(|q| (from + q) % n)
                .max_by(|&x, &y| {
                    super::cmp_by_strength(
                        (turns[x].abs(), smoothed[x]),
                        (turns[y].abs(), smoothed[y]),
                        center,
                    )
                })
                .unwrap_or(from);
            merged[k].1 = cut;
            merged[next].0 = cut;
        }
    }
    merged.retain(|&r| len(r) >= 2);
    merged
}

/// One greedy scan for straight runs along the travel direction (see
/// `detect_straight_runs`).
fn scan_runs(
    smoothed: &[(f64, f64)],
    turns: &[f64],
    corners: &[usize],
    n: usize,
) -> Vec<(usize, usize)> {
    let near_corner = |i: usize| -> bool {
        corners.iter().any(|&c| {
            (i + n - c) % n <= SPLIT_SNAP_SAMPLES
                || (c + n - i) % n <= SPLIT_SNAP_SAMPLES
        })
    };
    let mut runs = Vec::new();
    // Start scanning where no straight run can be (the sharpest corner,
    // else the most curved sample), so a seam-wrapping run is not split
    // in two. Chosen by geometry, so both scan directions start there.
    let center = super::sample_center(smoothed);
    let strongest = |cands: &mut dyn Iterator<Item = (usize, f64)>| {
        cands
            .max_by(|&(a, sa), &(b, sb)| {
                super::cmp_by_strength(
                    (sa, smoothed[a]),
                    (sb, smoothed[b]),
                    center,
                )
            })
            .map(|(i, _)| i)
    };
    let origin = strongest(&mut corners.iter().map(|&c| (c, turns[c].abs())))
        .or_else(|| {
            strongest(&mut (0..n).map(|i| {
                (i, chord_deviation(&nine_point_window(smoothed, i, n)))
            }))
        })
        .unwrap_or(0);
    let on_corner_rounding = |idx: usize| -> bool {
        corners.iter().any(|&c| {
            let d = (idx + n - c) % n;
            d.min(n - d) <= 3
        })
    };
    let mut i = origin;
    let mut consumed = 0usize;
    while consumed < n {
        // Never start growth inside a corner's rounding zone: a run
        // seeded on the rounded vertex can wander across the corner, and
        // its failure jump then skips where a clean run could begin.
        if on_corner_rounding(i % n) {
            i += 1;
            consumed += 1;
            continue;
        }
        // Grow [i, j] while straight under the envelope; corner-adjacent
        // starts get the looser floor (terminal flats sag mid-flat).
        let floor = if near_corner(i % n) {
            CORNER_FLAT_DEV_FLOOR
        } else {
            STRAIGHT_DEV_FLOOR
        };
        let mut j = i + 1;
        let mut buf: Vec<(f64, f64)> =
            vec![smoothed[i % n], smoothed[(i + 1) % n]];
        while j - i < n - 1 {
            buf.push(smoothed[(j + 1) % n]);
            let chord = dist(buf[0], buf[buf.len() - 1]);
            let allowed = floor.max(chord * STRAIGHT_DEV_SLOPE);
            if chord_deviation(&buf) > allowed {
                buf.pop();
                break;
            }
            j += 1;
        }
        let chord = dist(smoothed[i % n], smoothed[j % n]);
        let len = j - i;
        if len >= 2 {
            let min_chord = if (near_corner(i % n) && near_corner(j % n))
                || between_tight_rounds(
                    smoothed,
                    turns,
                    i % n,
                    j % n,
                    floor.max(chord * STRAIGHT_DEV_SLOPE),
                    n,
                ) {
                STRAIGHT_MIN_CHORD_AT_CORNER
            } else {
                STRAIGHT_MIN_CHORD
            };
            if chord >= min_chord {
                // Extend both ends with the relaxed floor: growth may
                // have started well past a corner's rounding tail,
                // leaving a gap that would become a degenerate collinear
                // cubic between the corner and the line.
                let relaxed_ok = |buf: &[(f64, f64)]| -> bool {
                    let c = dist(buf[0], buf[buf.len() - 1]);
                    chord_deviation(buf)
                        <= CORNER_FLAT_DEV_FLOOR.max(c * STRAIGHT_DEV_SLOPE)
                };
                let mut start = i as i64;
                let mut ext: Vec<(f64, f64)> = buf.clone();
                while (i as i64) - start < RUN_EXTEND_MAX_SAMPLES as i64
                    && (j as i64) - start < n as i64 - 1
                {
                    let prev = (start - 1).rem_euclid(n as i64) as usize;
                    let mut candidate = vec![smoothed[prev]];
                    candidate.extend_from_slice(&ext);
                    if !relaxed_ok(&candidate) {
                        break;
                    }
                    ext = candidate;
                    start -= 1;
                }
                let mut end = j as i64;
                while end - (j as i64) < RUN_EXTEND_MAX_SAMPLES as i64
                    && end - start < n as i64 - 1
                {
                    let next = (end + 1).rem_euclid(n as i64) as usize;
                    let mut candidate = ext.clone();
                    candidate.push(smoothed[next]);
                    if !relaxed_ok(&candidate) {
                        break;
                    }
                    ext = candidate;
                    end += 1;
                }
                // Keep an extension only when it reaches a corner;
                // otherwise it creeps into gentle curves and drags the
                // tangent point off its true position.
                let start_idx = start.rem_euclid(n as i64) as usize;
                let end_idx = end.rem_euclid(n as i64) as usize;
                let final_start =
                    if start_idx != i % n && near_corner(start_idx) {
                        start_idx
                    } else {
                        i % n
                    };
                let final_end = if end_idx != j % n && near_corner(end_idx) {
                    end_idx
                } else {
                    j % n
                };
                runs.push((final_start, final_end));
            }
        }
        consumed += (j - i).max(1);
        i = j.max(i + 1);
    }

    runs
}

/// Filter runs down to the anchored ones: axis-aligned, corner-
/// terminated, or chained to a run that is. An unanchored diagonal
/// blending into curves at both ends is a flat spot inside a deliberate
/// curve and must stay part of the curve.
fn keep_anchored_runs(
    runs: Vec<(usize, usize)>,
    smoothed: &[(f64, f64)],
    turns: &[f64],
    corners: &[usize],
    n: usize,
) -> Vec<(usize, usize)> {
    let cyc = |a: usize, b: usize| {
        let d = (a + n - b) % n;
        d.min(n - d)
    };
    let max_off = RUN_AXIS_MAX_DEG.to_radians().tan();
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
    let flank = |from: usize, back: bool| -> f64 {
        (1..=ARC_FLAT_FLANK_WINDOW)
            .map(|q| {
                let idx = if back {
                    (from + n - q % n) % n
                } else {
                    (from + q) % n
                };
                turns[idx]
            })
            .sum::<f64>()
            .to_degrees()
    };
    let mut keep: Vec<bool> = runs
        .iter()
        .map(|&(s, e)| {
            let a = smoothed[s];
            let b = smoothed[e];
            let (dx, dy) = ((b.0 - a.0).abs(), (b.1 - a.1).abs());
            let dir_ok = (dx > dy && dy <= dx * max_off)
                || (dy > dx && dx <= dy * max_off);
            let corner_anchored = corners.iter().any(|&c| {
                cyc(s, c) <= 2 * SPLIT_SNAP_SAMPLES
                    || cyc(e, c) <= 2 * SPLIT_SNAP_SAMPLES
            });
            // Arc-flat veto: same-sign curving flanks + a short,
            // corner-free run = the flat of an arc, not a line.
            if !corner_anchored {
                let before = flank(s, true);
                let after = flank(e, false);
                let chord = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
                if before.signum() == after.signum()
                    && before.abs() >= ARC_FLAT_MIN_FLANK_DEG
                    && after.abs() >= ARC_FLAT_MIN_FLANK_DEG
                    && before.abs() <= ARC_FLAT_MAX_FLANK_DEG
                    && after.abs() <= ARC_FLAT_MAX_FLANK_DEG
                    && chord < diag * ARC_FLAT_MAX_CHORD_FRAC
                {
                    return false;
                }
            }
            dir_ok || corner_anchored
        })
        .collect();
    let anchored_direct = keep.clone();
    // Propagate anchoring through endpoint-adjacent runs (line chains).
    loop {
        let mut changed = false;
        for idx in 0..runs.len() {
            if keep[idx] {
                continue;
            }
            let (s, e) = runs[idx];
            let linked = runs.iter().enumerate().any(|(k, &(s2, e2))| {
                k != idx
                    && keep[k]
                    && [cyc(s, s2), cyc(s, e2), cyc(e, s2), cyc(e, e2)]
                        .into_iter()
                        .any(|d| d <= SPLIT_SNAP_SAMPLES)
            });
            if linked {
                keep[idx] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if crate::ml::mldata::enabled() {
        for (idx, &(rs, re)) in runs.iter().enumerate() {
            let a = smoothed[rs];
            let b = smoothed[re];
            let (dx, dy) = ((b.0 - a.0).abs(), (b.1 - a.1).abs());
            let chord = (dx * dx + dy * dy).sqrt();
            let mid = smoothed[(rs + (re + n - rs) % n / 2) % n];
            let corner_anchored = corners.iter().any(|&c| {
                cyc(rs, c) <= 2 * SPLIT_SNAP_SAMPLES
                    || cyc(re, c) <= 2 * SPLIT_SNAP_SAMPLES
            });
            crate::ml::mldata::log(
                "line_anchor",
                Some(mid),
                &[
                    ("run_len", ((re + n - rs) % n) as f64),
                    ("axis_off", dx.min(dy) / dx.max(dy).max(1e-9)),
                    ("corner_anchored", f64::from(corner_anchored)),
                    ("flank_before_deg", flank(rs, true)),
                    ("flank_after_deg", flank(re, false)),
                    ("chord_frac", chord / diag.max(1e-9)),
                    ("linked", f64::from(keep[idx] && !anchored_direct[idx])),
                ],
                if keep[idx] { "keep" } else { "drop" },
            );
        }
    }
    runs.into_iter()
        .zip(keep)
        .filter_map(|(r, k)| k.then_some(r))
        .collect()
}

/// Ratio between the sag an arc of the flank curvature would show over
/// the run's chord and the deviation the run actually stayed under.
const ROUND_FLAT_MIN_SAG_RATIO: f64 = 4.0;

/// True when the straight run `start..end` sits between two tight
/// rounds: on both sides, the mean curvature of the next
/// `ARC_FLAT_FLANK_WINDOW` samples is so high that an arc of that
/// curvature would sag `ROUND_FLAT_MIN_SAG_RATIO` times more over the
/// run's chord than the run deviates. Such a run cannot be the flat
/// part of the neighboring arc, so it is a drawn flat between rounded
/// corners (a rounded stem terminal), and it takes the corner minimum
/// chord. A flat inside a smooth arc has a sag ratio near 1.
fn between_tight_rounds(
    smoothed: &[(f64, f64)],
    turns: &[f64],
    start: usize,
    end: usize,
    allowed_dev: f64,
    n: usize,
) -> bool {
    let chord = dist(smoothed[start], smoothed[end]);
    if chord < STRAIGHT_MIN_CHORD_AT_CORNER || n < 4 * ARC_FLAT_FLANK_WINDOW {
        return false;
    }
    // Mean |curvature| (rad/px) over the flank window beyond `from`.
    let flank_curvature = |from: usize, back: bool| -> f64 {
        let idx = |q: usize| {
            if back {
                (from + n - q) % n
            } else {
                (from + q) % n
            }
        };
        let turn: f64 =
            (1..=ARC_FLAT_FLANK_WINDOW).map(|q| turns[idx(q)]).sum();
        let length: f64 = (1..=ARC_FLAT_FLANK_WINDOW)
            .map(|q| dist(smoothed[idx(q - 1)], smoothed[idx(q)]))
            .sum();
        if length > 0.0 {
            turn.abs() / length
        } else {
            0.0
        }
    };
    let min_sag = ROUND_FLAT_MIN_SAG_RATIO * allowed_dev;
    [flank_curvature(start, true), flank_curvature(end, false)]
        .into_iter()
        .all(|k| chord * chord * k / 8.0 >= min_sag)
}

/// The 9 samples centered on `center` (cyclic).
fn nine_point_window(
    smoothed: &[(f64, f64)],
    center: usize,
    n: usize,
) -> Vec<(f64, f64)> {
    (0..9).map(|k| smoothed[(center + n + k - 4) % n]).collect()
}
