// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Candidate generators for on-curve nodes (shadow mode).
//!
//! Each generator reads the whole cyclic ring and the image [`Scale`] and
//! nothing else; no generator reads the output of another, except `Free`,
//! which by definition fills the gaps that the others leave. Windows are
//! multiples of the softness or the stroke, deviations are multiples of
//! the noise, and ties are broken by coordinates, not by sample index.
//! Positions are fractional sample indices on the resampled raw ring.

use super::scale::Scale;
use crate::pipeline::order::{cmp_by_strength, point_center};
use crate::pipeline::vectorize::fit::{
    Detections, gaussian_smooth_closed, vertex_turns,
};

/// Smoothing of the extremum ring, in softness units.
const EXTREMUM_SMOOTH_SOFTNESS: f64 = 1.0;
/// Minimum prominence of an extremum and plateau tolerance, in noise units.
const EXTREMUM_PROMINENCE_NOISE: f64 = 1.0;
/// Half-width of the extremum parabola fit, in softness units.
const EXTREMUM_FIT_SOFTNESS: f64 = 2.0;
/// Smoothing of the curvature ring, in softness units.
const CURVATURE_SMOOTH_SOFTNESS: f64 = 1.8;
/// Lobes of the curvature sign with less integrated turn are merged.
const INFLECTION_MIN_LOBE_DEG: f64 = 3.0;
/// Line-consistency tolerance, in noise units: the design reference of
/// 1.15 times a 99th-percentile noise, times 2.576 / 1.645 for the 90th
/// percentile that [`Scale`] measures.
const LINE_TOLERANCE_NOISE: f64 = 1.8;
/// Minimum line length, in softness units.
const LINE_MIN_SOFTNESS: f64 = 4.0;
/// The onset fit stops where the boundary turns this far from the line...
const ONSET_MAX_TURN_DEG: f64 = 30.0;
/// ...or deviates by this fraction of the stroke.
const ONSET_MAX_DEVIATION_STROKE: f64 = 0.25;
/// Free candidates: gaps of more than twice this turn get points at about
/// this spacing of turn.
const FREE_TURN_DEG: f64 = 60.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::pipeline::vectorize) enum CandidateKind {
    Corner,
    ExtremumX,
    ExtremumY,
    Inflection,
    Tangent,
    RoundEnd,
    Free,
}

impl CandidateKind {
    pub(in crate::pipeline::vectorize) fn name(self) -> &'static str {
        match self {
            CandidateKind::Corner => "corner",
            CandidateKind::ExtremumX => "extremum_x",
            CandidateKind::ExtremumY => "extremum_y",
            CandidateKind::Inflection => "inflection",
            CandidateKind::Tangent => "tangent",
            CandidateKind::RoundEnd => "round_end",
            CandidateKind::Free => "free",
        }
    }
}

#[derive(Debug, Clone)]
pub(in crate::pipeline::vectorize) struct Candidate {
    pub(in crate::pipeline::vectorize) kind: CandidateKind,
    /// Fractional sample index on the resampled ring.
    pub(in crate::pipeline::vectorize) pos: f64,
    pub(in crate::pipeline::vectorize) at: (f64, f64),
    /// A position at one standard error from the primary estimate.
    pub(in crate::pipeline::vectorize) alt: bool,
    pub(in crate::pipeline::vectorize) evidence: Vec<(&'static str, f64)>,
}

/// Ring point at a fractional cyclic index.
pub(in crate::pipeline::vectorize) fn ring_at(
    ring: &[(f64, f64)],
    pos: f64,
) -> (f64, f64) {
    let n = ring.len() as f64;
    let p = pos.rem_euclid(n);
    let i = p.floor() as usize % ring.len();
    let j = (i + 1) % ring.len();
    let t = p - p.floor();
    (
        ring[i].0 + (ring[j].0 - ring[i].0) * t,
        ring[i].1 + (ring[j].1 - ring[i].1) * t,
    )
}

/// Lexicographic order of points, for symmetric tie-breaks.
fn coord_cmp(a: (f64, f64), b: (f64, f64)) -> std::cmp::Ordering {
    a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))
}

/// A corner of the current plan as the section fit reconstructs it.
#[derive(Debug, Clone, Copy)]
pub(in crate::pipeline::vectorize) struct PlanCorner {
    /// Sample index of the corner split on the ring.
    pub(in crate::pipeline::vectorize) idx: usize,
    /// The reconstructed corner (`fit::reconstruct_corners`), or the
    /// smoothed boundary sample where the reconstruction keeps it there.
    pub(in crate::pipeline::vectorize) at: (f64, f64),
    /// True for a corner that the bracket detector added.
    pub(in crate::pipeline::vectorize) bracket: bool,
}

/// Everything the generators read for one contour.
pub(in crate::pipeline::vectorize) struct RingInput<'a> {
    /// The current detections (rounds are read from them).
    pub(in crate::pipeline::vectorize) det: &'a Detections,
    /// The corners of the current plan, reconstructed.
    pub(in crate::pipeline::vectorize) corners: Vec<PlanCorner>,
    /// The raw boundary resampled at `SAMPLE_SPACING` from the canonical
    /// start and in the canonical orientation of the extracted contour
    /// (`subpixel::canonicalize`): the ring of the plan before smoothing.
    /// Every other generator reads only this.
    pub(in crate::pipeline::vectorize) ring: Vec<(f64, f64)>,
    pub(in crate::pipeline::vectorize) softness: f64,
    pub(in crate::pipeline::vectorize) stroke: f64,
    pub(in crate::pipeline::vectorize) noise: f64,
}

impl<'a> RingInput<'a> {
    pub(in crate::pipeline::vectorize) fn new(
        det: &'a Detections,
        corners: Vec<PlanCorner>,
        scale: &Scale,
        noise: f64,
    ) -> Self {
        let finite =
            |v: f64, d: f64| if v.is_finite() && v > 0.0 { v } else { d };
        RingInput {
            det,
            corners,
            ring: det.resampled.clone(),
            softness: finite(scale.softness, 1.7).max(1.0),
            stroke: finite(scale.stroke, 94.0),
            noise: finite(noise, finite(scale.noise, 0.05)).max(0.005),
        }
    }
    fn ring(&self) -> &[(f64, f64)] {
        &self.ring
    }
    fn step(&self) -> f64 {
        let r = self.ring();
        let n = r.len();
        let per: f64 = (0..n)
            .map(|i| {
                let a = r[i];
                let b = r[(i + 1) % n];
                (b.0 - a.0).hypot(b.1 - a.1)
            })
            .sum();
        per / n as f64
    }
}

/// All candidates of one contour, sorted by position.
pub(in crate::pipeline::vectorize) fn generate(
    input: &RingInput,
) -> Vec<Candidate> {
    let mut out = Vec::new();
    out.extend(corners(input));
    out.extend(round_ends(input));
    out.extend(extrema(input));
    out.extend(inflections(input));
    out.extend(tangents(input));
    let free = free(input, &out);
    out.extend(free);
    out.sort_by(|a, b| a.pos.total_cmp(&b.pos).then(a.kind.cmp(&b.kind)));
    out
}

/// Corners of the current plan, at their reconstructed positions.
fn corners(input: &RingInput) -> Vec<Candidate> {
    input
        .corners
        .iter()
        .map(|c| Candidate {
            kind: CandidateKind::Corner,
            pos: c.idx as f64,
            at: c.at,
            alt: false,
            evidence: vec![("bracket", if c.bracket { 1.0 } else { 0.0 })],
        })
        .collect()
}

/// Ends of the designed rounds of the current bracket detector.
fn round_ends(input: &RingInput) -> Vec<Candidate> {
    let d = input.det;
    let n = d.smoothed.len();
    let mut v = Vec::new();
    for &(a, b) in &d.rounds {
        let len = ((b + n - a) % n) as f64 * input.step();
        for i in [a, b] {
            v.push(Candidate {
                kind: CandidateKind::RoundEnd,
                pos: i as f64,
                at: d.smoothed[i],
                alt: false,
                evidence: vec![("round_len_stroke", len / input.stroke)],
            });
        }
    }
    v
}

/// Least-squares parabola vertex of `f` over sample offsets `-h..=h`
/// around `c`; `None` when the parabola is flat.
fn parabola_vertex(f: &dyn Fn(isize) -> f64, h: isize) -> Option<f64> {
    let (mut s2, mut s4, mut t0, mut t1, mut t2, mut m) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for q in -h..=h {
        let x = q as f64;
        let y = f(q);
        s2 += x * x;
        s4 += x * x * x * x;
        t0 += y;
        t1 += x * y;
        t2 += x * x * y;
        m += 1.0;
    }
    // Symmetric window: odd moments vanish.
    let det = s4 * m - s2 * s2;
    if det.abs() < 1e-12 || s2 < 1e-12 {
        return None;
    }
    let a = (t2 * m - s2 * t0) / det;
    let b = t1 / s2;
    if a.abs() < 1e-9 {
        return None;
    }
    Some(-b / (2.0 * a))
}

/// Every local extremum of x and y on a ring smoothed at the softness,
/// with prominence above the noise; positioned by a parabola fit over the
/// plateau (the samples within the tolerance of the extreme value).
fn extrema(input: &RingInput) -> Vec<Candidate> {
    let ring = input.ring();
    let n = ring.len();
    let step = input.step();
    let sm = gaussian_smooth_closed(
        ring,
        (EXTREMUM_SMOOTH_SOFTNESS * input.softness / step).max(0.5),
    );
    let tol = EXTREMUM_PROMINENCE_NOISE * input.noise;
    let fit_h = (EXTREMUM_FIT_SOFTNESS * input.softness / step).ceil() as isize;
    let mut out = Vec::new();
    for axis in 0..2 {
        let v = |k: isize| -> f64 {
            let p = sm[k.rem_euclid(n as isize) as usize];
            if axis == 0 { p.0 } else { p.1 }
        };
        for k in 0..n as isize {
            let c = v(k);
            for sign in [1.0, -1.0] {
                let rel = |q: isize| sign * (v(q) - c);
                // A maximal run of equal samples (an edge along the axis
                // keeps the coordinate exactly), strictly above the
                // samples on both sides; found at its first sample.
                if rel(k - 1) >= 0.0 {
                    continue;
                }
                let mut run = 1isize;
                while run < n as isize && rel(k + run) == 0.0 {
                    run += 1;
                }
                if run >= n as isize || rel(k + run) >= 0.0 {
                    continue;
                }
                // Prominence: walk each way until a more extreme sample.
                let walk = |dir: isize| -> f64 {
                    let mut lowest = 0.0f64;
                    for q in 1..n as isize {
                        let r = rel(k + dir * q);
                        if r > 0.0 {
                            break;
                        }
                        lowest = lowest.min(r);
                    }
                    -lowest
                };
                let prom = walk(-1).min(walk(1));
                if prom < tol {
                    continue;
                }
                let mut lo = 0isize;
                while -lo < n as isize / 2 && rel(k + lo - 1) >= -tol {
                    lo -= 1;
                }
                let mut hi = 0isize;
                while hi < n as isize / 2 && rel(k + hi + 1) >= -tol {
                    hi += 1;
                }
                let mid2 = 2 * k + lo + hi; // twice the plateau centre
                let centre = mid2 as f64 / 2.0;
                let h = fit_h.max((hi - lo) / 2 + 1);
                let c0 = mid2.div_euclid(2);
                let off = centre - c0 as f64;
                // A plateau wider than the fit window is a flat (a line
                // along the axis): its centre. Otherwise the vertex of a
                // parabola over the plateau.
                // A plateau centre between two samples gets the mean of
                // the fits centred on both, so that the reversed ring
                // gives the same vertex.
                let fit_at = |c: isize| {
                    parabola_vertex(&|q| v(c + q), h)
                        .map(|x| {
                            (c as f64 + x)
                                .clamp((k + lo) as f64, (k + hi) as f64)
                        })
                        .unwrap_or(centre)
                };
                let vertex = if hi - lo > 2 * fit_h {
                    centre
                } else if off > 0.0 {
                    0.5 * (fit_at(c0) + fit_at(c0 + 1))
                } else {
                    fit_at(c0)
                };
                let pos = vertex.rem_euclid(n as f64);
                out.push(Candidate {
                    kind: if axis == 0 {
                        CandidateKind::ExtremumX
                    } else {
                        CandidateKind::ExtremumY
                    },
                    pos,
                    at: ring_at(ring, pos),
                    alt: false,
                    evidence: vec![
                        ("prominence_noise", prom / input.noise),
                        (
                            "plateau_stroke",
                            (hi - lo) as f64 * step / input.stroke,
                        ),
                    ],
                });
            }
        }
    }
    out
}

/// Every sign change of the curvature smoothed at the softness, after
/// merging lobes whose integrated turn is under the minimum (smallest
/// first, ties by coordinates).
fn inflections(input: &RingInput) -> Vec<Candidate> {
    let ring = input.ring();
    let n = ring.len();
    let step = input.step();
    let sk = gaussian_smooth_closed(
        ring,
        (CURVATURE_SMOOTH_SOFTNESS * input.softness / step).max(0.5),
    );
    let turn = vertex_turns(&sk);
    let sign = |k: usize| turn[k] >= 0.0;
    let Some(first) = (0..n).find(|&k| sign(k) != sign((k + n - 1) % n)) else {
        return Vec::new();
    };
    // Lobes as (start, len, turn).
    let mut lobes: Vec<(usize, usize, f64)> = Vec::new();
    let mut k = first;
    let mut visited = 0;
    while visited < n {
        let start = k;
        let s = sign(k);
        let mut len = 0;
        let mut t = 0.0;
        while visited < n && sign(k) == s {
            t += turn[k];
            len += 1;
            visited += 1;
            k = (k + 1) % n;
        }
        lobes.push((start, len, t));
    }
    let min_turn = INFLECTION_MIN_LOBE_DEG.to_radians();
    let mid_pt = |l: &(usize, usize, f64)| sk[(l.0 + l.1 / 2) % n];
    // Lobes alternate in sign around the closed ring, so their number is
    // even; merging a lobe with its two neighbours removes two.
    while lobes.len() >= 2 {
        let (idx, small) = lobes
            .iter()
            .enumerate()
            .min_by(|a, b| {
                a.1.2
                    .abs()
                    .total_cmp(&b.1.2.abs())
                    .then(coord_cmp(mid_pt(a.1), mid_pt(b.1)))
            })
            .map(|(i, l)| (i, *l))
            .unwrap();
        if small.2.abs() >= min_turn {
            break;
        }
        let m = lobes.len();
        if m <= 3 {
            return Vec::new();
        }
        let prev = (idx + m - 1) % m;
        let next = (idx + 1) % m;
        let merged = (
            lobes[prev].0,
            lobes[prev].1 + small.1 + lobes[next].1,
            lobes[prev].2 + small.2 + lobes[next].2,
        );
        // Replace prev with merged, remove idx and next.
        lobes[prev] = merged;
        let mut rm = [idx, next];
        rm.sort_unstable();
        lobes.remove(rm[1]);
        lobes.remove(rm[0]);
    }
    if lobes.len() < 2 {
        return Vec::new();
    }
    let m = lobes.len();
    let mut out = Vec::new();
    for i in 0..m {
        let a = lobes[i];
        let b = lobes[(i + 1) % m];
        // The inflection is the middle of the region between the lobes
        // where the turn stays within the lobe minimum: the end of lobe a
        // less its last half minimum of turn, and the start of lobe b plus
        // its first half minimum.
        let eps = 0.5 * min_turn;
        let mut s1 = a.0 + a.1 - 1; // unwrapped index
        let mut acc = 0.0;
        while s1 > a.0 {
            acc += turn[s1 % n];
            if acc.abs() >= eps && acc.signum() == a.2.signum() {
                break;
            }
            s1 -= 1;
        }
        // Lobes are contiguous: b starts where a ends.
        let b0 = a.0 + a.1;
        let mut s2 = b0;
        let mut acc = 0.0;
        while s2 < b0 + b.1 - 1 {
            acc += turn[s2 % n];
            if acc.abs() >= eps && acc.signum() == b.2.signum() {
                break;
            }
            s2 += 1;
        }
        let pos = ((s1 + s2) as f64 / 2.0).rem_euclid(n as f64);
        out.push(Candidate {
            kind: CandidateKind::Inflection,
            pos,
            at: ring_at(ring, pos),
            alt: false,
            evidence: vec![
                ("turn_before_deg", a.2.abs().to_degrees()),
                ("turn_after_deg", b.2.abs().to_degrees()),
            ],
        });
    }
    out
}

/// Total-least-squares line through ring samples `i..=j` (cyclic, j may
/// exceed n): centroid and unit direction.
fn fit_line(
    ring: &[(f64, f64)],
    i: isize,
    j: isize,
) -> ((f64, f64), (f64, f64)) {
    let n = ring.len() as isize;
    let at = |k: isize| ring[k.rem_euclid(n) as usize];
    let m = (j - i + 1) as f64;
    let (mut cx, mut cy) = (0.0, 0.0);
    for k in i..=j {
        let p = at(k);
        cx += p.0;
        cy += p.1;
    }
    cx /= m;
    cy /= m;
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    for k in i..=j {
        let p = at(k);
        let (dx, dy) = (p.0 - cx, p.1 - cy);
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    ((cx, cy), (theta.cos(), theta.sin()))
}

fn max_dev(
    ring: &[(f64, f64)],
    i: isize,
    j: isize,
    c: (f64, f64),
    u: (f64, f64),
) -> f64 {
    let n = ring.len() as isize;
    let mut m = 0.0f64;
    for k in i..=j {
        let p = ring[k.rem_euclid(n) as usize];
        m = m.max(((p.0 - c.0) * u.1 - (p.1 - c.1) * u.0).abs());
    }
    m
}

/// Result of the onset fit at one end of a line.
struct Onset {
    /// Fractional ring index of the tangent point.
    pos: f64,
    /// Standard error of `pos` (samples).
    se: f64,
    /// Radius of the onset curve (px), signed by side.
    radius: f64,
    /// Largest deviation from the line beyond the onset (px).
    rise: f64,
    /// Fractional ring index of the onset of a cubic deviation profile.
    pos_g2: Option<f64>,
}

/// Fit `d(t) = A max(0, t - t0)^2` to the deviation from the line beyond
/// one end. `from` is the inner sample, `dir` the outward step (+1 or -1).
#[allow(clippy::too_many_arguments)] // the line, the end and the window
fn onset_fit(
    input: &RingInput,
    sk: &[(f64, f64)],
    c: (f64, f64),
    u: (f64, f64),
    from: isize,
    end: isize,
    dir: isize,
    max_out: isize,
) -> Option<Onset> {
    let ring = input.ring();
    let n = ring.len() as isize;
    let at = |k: isize| ring[k.rem_euclid(n) as usize];
    let cap = ONSET_MAX_DEVIATION_STROKE * input.stroke;
    let max_turn = ONSET_MAX_TURN_DEG.to_radians().cos();
    // Outward orientation of the line direction.
    let pe = at(end);
    let pf = at(from);
    let mut u = u;
    if (pe.0 - pf.0) * u.0 + (pe.1 - pf.1) * u.1 < 0.0 {
        u = (-u.0, -u.1);
    }
    let mut ts = Vec::new();
    let mut ds = Vec::new();
    let mut ks = Vec::new();
    // The model runs over arc length from the inner sample. The window
    // ends where the boundary turns or deviates past the limits, plus a
    // tail of twice the softness so that a corner (whose deviation grows
    // at once) still has samples beyond it.
    let step = input.step();
    let tail = (2.0 * input.softness / step).ceil() as isize;
    let mut stop: Option<isize> = None;
    let mut k = from;
    loop {
        let p = at(k);
        let (dx, dy) = (p.0 - c.0, p.1 - c.1);
        let t = (k - from).abs() as f64 * step;
        let d = dx * u.1 - dy * u.0;
        let beyond = (k - end) * dir;
        if let Some(s0) = stop {
            if (k - s0).abs() > tail {
                break;
            }
        } else if beyond > 0 {
            let a = sk[(k - 1).rem_euclid(n) as usize];
            let b = sk[(k + 1).rem_euclid(n) as usize];
            let (tx, ty) = (b.0 - a.0, b.1 - a.1);
            let tl = tx.hypot(ty);
            let cosang = if tl > 1e-12 {
                (tx * u.0 + ty * u.1) * dir as f64 / tl
            } else {
                1.0
            };
            if cosang < max_turn || d.abs() > cap || beyond > max_out {
                stop = Some(k);
            }
        }
        ts.push(t);
        ds.push(d);
        ks.push(k);
        k += dir;
        if (k - from).abs() >= n / 2 {
            break;
        }
    }
    let m = ts.len();
    if m < 6 {
        return None;
    }
    let sse_p = |t0: f64, p: i32| -> (f64, f64) {
        let (mut sdp, mut spp, mut sdd) = (0.0, 0.0, 0.0);
        for q in 0..m {
            let phi = (ts[q] - t0).max(0.0).powi(p);
            sdp += ds[q] * phi;
            spp += phi * phi;
            sdd += ds[q] * ds[q];
        }
        if spp < 1e-18 {
            return (sdd, 0.0);
        }
        let a = sdp / spp;
        (sdd - a * sdp, a)
    };
    let sse_at = |t0: f64| sse_p(t0, 2);
    // Grid over the sample positions, the last few excluded so the fit
    // has support beyond the onset.
    let last = m.saturating_sub(3);
    // The same fit with a cubic onset, `d = A max(0, t - t0)^3`: a join
    // where the curvature starts at zero (a curve whose first handle is
    // long, or a G2 join) leaves the line that way, and the quadratic
    // model puts its onset late, where the deviation reaches the noise.
    let pos_g2 = {
        let s3: Vec<f64> = (0..last).map(|q| sse_p(ts[q], 3).0).collect();
        s3.iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .filter(|&(b, _)| b > 0 && b + 1 < last)
            .map(|(b, _)| {
                let (y0, y1, y2) = (s3[b - 1], s3[b], s3[b + 1]);
                let den = y0 - 2.0 * y1 + y2;
                let f = if den > 1e-18 {
                    ((y0 - y2) / (2.0 * den)).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                // Samples are one step apart along the arc.
                ks[b] as f64 + f * dir as f64
            })
    };
    let sses: Vec<f64> = (0..last).map(|q| sse_at(ts[q]).0).collect();
    let (best, _) =
        sses.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1))?;
    // An onset is an interior minimum of the fit error; a minimum at the
    // edge of the window is no onset.
    if best == 0 || best + 1 >= last {
        return None;
    }
    // Sub-sample refinement and standard error from the SSE curvature.
    let (mut t0, mut se_t) = (ts[best], f64::NAN);
    if best > 0 && best + 1 < last {
        let (y0, y1, y2) = (sses[best - 1], sses[best], sses[best + 1]);
        let h = (ts[best + 1] - ts[best - 1]) / 2.0;
        let curv = (y0 - 2.0 * y1 + y2) / (h * h);
        if curv > 1e-18 {
            let shift = (y0 - y2) / (2.0 * (y0 - 2.0 * y1 + y2)) * h;
            t0 += shift.clamp(-h, h);
            se_t = (2.0 * input.noise * input.noise / curv).sqrt();
        }
    }
    let (_, a) = sse_at(t0);
    // Map t0 back to a ring position.
    let mut pos = ks[best] as f64;
    for q in 0..m - 1 {
        if ts[q] <= t0 && t0 <= ts[q + 1] && ts[q + 1] > ts[q] {
            let f = (t0 - ts[q]) / (ts[q + 1] - ts[q]);
            pos = ks[q] as f64 + f * dir as f64;
            break;
        }
    }
    let se = if se_t.is_finite() { se_t / step } else { 1.0 };
    let rise = (0..m)
        .filter(|&q| ts[q] > t0)
        .map(|q| ds[q].abs())
        .fold(0.0f64, f64::max);
    Some(Onset {
        pos,
        rise,
        pos_g2,
        se: se.clamp(0.25, 64.0),
        radius: if a.abs() > 1e-12 {
            1.0 / (2.0 * a)
        } else {
            f64::INFINITY
        },
    })
}

/// Residuals of the samples between `lo` and `hi` against their
/// least-squares line: rms (px) and the reduction of the squared-residual
/// sum by a quadratic in the line coordinate (px^2).
fn interior_stats(ring: &[(f64, f64)], lo: f64, hi: f64) -> Option<(f64, f64)> {
    let n = ring.len() as isize;
    let (li, lj) = (lo.ceil() as isize, hi.floor() as isize);
    if lj - li < 4 {
        return None;
    }
    let (c, u) = fit_line(ring, li, lj);
    let mut s = [0f64; 5];
    let mut r = [0f64; 3];
    let mut sdd = 0.0;
    let m = (lj - li + 1) as f64;
    let t_mid = {
        let p = ring[((li + lj) / 2).rem_euclid(n) as usize];
        (p.0 - c.0) * u.0 + (p.1 - c.1) * u.1
    };
    let half = (hi - lo).max(1.0) / 2.0;
    for k in li..=lj {
        let p = ring[k.rem_euclid(n) as usize];
        let (dx, dy) = (p.0 - c.0, p.1 - c.1);
        let t = (dx * u.0 + dy * u.1 - t_mid) / half;
        let d = dx * u.1 - dy * u.0;
        let mut tp = 1.0;
        for item in &mut s {
            *item += tp;
            tp *= t;
        }
        r[0] += d;
        r[1] += d * t;
        r[2] += d * t * t;
        sdd += d * d;
    }
    let a = [[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]];
    let reduction = match super::scale::inverse3(&a) {
        Some(inv) => {
            let coef: Vec<f64> = (0..3)
                .map(|i| inv[i][0] * r[0] + inv[i][1] * r[1] + inv[i][2] * r[2])
                .collect();
            // SSE_quad = sdd - coef . r; the line fit has SSE_line = sdd
            // (the line's own constant and slope are already removed).
            let explained: f64 = coef.iter().zip(&r).map(|(c, r)| c * r).sum();
            explained
        }
        None => 0.0,
    };
    Some(((sdd / m).sqrt(), reduction))
}

/// Maximal line-consistent intervals `(i, j)` of `ring` found by a forward
/// scan: `j` is the largest end with `i..=j` consistent, and the interval
/// is kept when it is not inside the one of `i - 1`.
fn forward_maximal(
    ring: &[(f64, f64)],
    tau: f64,
    min_len: isize,
) -> Vec<(isize, isize)> {
    let n = ring.len() as isize;
    let consistent = |i: isize, j: isize| -> bool {
        let (c, u) = fit_line(ring, i, j);
        max_dev(ring, i, j, c, u) <= tau
    };
    let mut j_end = vec![0isize; n as usize];
    let mut j = 1isize;
    for i in 0..n {
        j = j.max(i + 1);
        while j > i + 1 && !consistent(i, j) {
            j -= 1;
        }
        while j + 1 < i + n - 1 && consistent(i, j + 1) {
            j += 1;
        }
        j_end[i as usize] = j;
    }
    (0..n)
        .filter_map(|i| {
            let prev = if i == 0 {
                j_end[(n - 1) as usize] - n
            } else {
                j_end[(i - 1) as usize]
            };
            let je = j_end[i as usize];
            (je > prev && je - i >= min_len).then_some((i, je))
        })
        .collect()
}

/// Ends of maximal line-consistent intervals, positioned by an onset fit
/// at each end. The intervals come from a forward and a backward scan, so
/// the set does not depend on the ring direction. Intervals that a circle
/// of the onset radius could also produce are dropped. Onset positions of
/// all kept lines closer than the softness are merged (single linkage),
/// which does not depend on their order.
fn tangents(input: &RingInput) -> Vec<Candidate> {
    let ring = input.ring();
    let n = ring.len() as isize;
    let nf = n as f64;
    let step = input.step();
    let tau = LINE_TOLERANCE_NOISE * input.noise;
    let min_len = (LINE_MIN_SOFTNESS * input.softness / step).ceil() as isize;
    if n < 4 * min_len.max(3) {
        return Vec::new();
    }
    let mut intervals = forward_maximal(ring, tau, min_len);
    // The reversed ring keeps sample 0 at index 0: it is the ring that a
    // mirrored image gives (the canonical start is the same point and the
    // canonical orientation reverses the order), so the forward scan of a
    // mirrored image is the backward scan here.
    let rev: Vec<(f64, f64)> =
        (0..n).map(|k| ring[((n - k) % n) as usize]).collect();
    for (i, j) in forward_maximal(&rev, tau, min_len) {
        // Reversed index k is ring index n - k.
        let (a, b) = (n - j, n - i);
        let a2 = a.rem_euclid(n);
        intervals.push((a2, b + (a2 - a)));
    }
    intervals.sort_unstable();
    intervals.dedup();
    let sk = gaussian_smooth_closed(
        ring,
        (CURVATURE_SMOOTH_SOFTNESS * input.softness / step).max(0.5),
    );
    // Onsets of the kept lines: (pos, se, radius, line length px, rms).
    let mut onsets: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
    let mut onsets_g2: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
    for &(i, je) in &intervals {
        // Onset fits with the line refitted between the onsets.
        let (mut lo, mut hi) = (i as f64, je as f64);
        let mut result = None;
        for _ in 0..2 {
            let (li, lj) = (lo.round() as isize, hi.round() as isize);
            if lj - li < 3 {
                result = None;
                break;
            }
            let (c, u) = fit_line(ring, li, lj);
            // Floor for the left end, ceiling for the right: the same
            // samples in both ring directions.
            let mid_l = (li + lj).div_euclid(2);
            let mid_r = (li + lj + 1).div_euclid(2);
            let max_out = (je - i).max((0.5 * input.stroke / step) as isize);
            let a = onset_fit(input, &sk, c, u, mid_l, li, -1, max_out);
            let b = onset_fit(input, &sk, c, u, mid_r, lj, 1, max_out);
            let (Some(a), Some(b)) = (a, b) else {
                result = None;
                break;
            };
            lo = a.pos;
            hi = b.pos;
            let rms = 0.0;
            result = Some((a, b, rms));
        }
        let Some((a, b, _)) = result else { continue };
        let Some((rms, _)) = interior_stats(ring, a.pos, b.pos) else {
            continue;
        };
        // A chord of a circle of the onset radius deviates from its
        // least-squares line by at most `tau` while its sagitta stays
        // under 1.5 tau, so it can pass for a line up to the length L with
        // L^2 / (8 R) = 1.5 tau. A line is longer than that.
        let len = b.pos - a.pos;
        let len_px = len * step;
        let radius = a.radius.abs().min(b.radius.abs());
        // Between the onsets the boundary is a line within the noise: its
        // rms residual stays under the tolerance. Beyond each onset the
        // boundary leaves the tolerance band (else the end is no end).
        if len < min_len as f64
            || len < 2.0 * (a.se + b.se)
            || len_px * len_px / (8.0 * radius) <= 1.5 * tau
            || rms.is_nan()
            || rms > tau
            || a.rise <= tau
            || b.rise <= tau
        {
            continue;
        }
        for o in [&a, &b] {
            onsets.push((o.pos.rem_euclid(nf), o.se, o.radius, len_px, rms));
            if let Some(p) = o.pos_g2 {
                onsets_g2.push((p.rem_euclid(nf), o.se, o.radius, len_px, rms));
            }
        }
    }
    let link = input.softness / step;
    let mut out = emit_onsets(input, onsets, link, 2.0);
    // Cubic-profile onsets where no quadratic-profile onset is within the
    // link distance.
    let primary: Vec<f64> =
        out.iter().filter(|c| !c.alt).map(|c| c.pos).collect();
    out.extend(
        emit_onsets(input, onsets_g2, link, 3.0)
            .into_iter()
            .filter(|c| !c.alt)
            .filter(|c| {
                primary.iter().all(|&p| {
                    let d = (c.pos - p).rem_euclid(nf);
                    d.min(nf - d) > link
                })
            }),
    );
    out
}

/// Tangent candidates from onset positions `(pos, se, radius, line length
/// px, rms)`: single-linkage clusters at `link` samples on the cyclic
/// ring, each at the mean of its members; `power` is the exponent of the
/// deviation profile that the onsets were fitted with.
fn emit_onsets(
    input: &RingInput,
    mut onsets: Vec<(f64, f64, f64, f64, f64)>,
    link: f64,
    power: f64,
) -> Vec<Candidate> {
    let ring = input.ring();
    let nf = ring.len() as f64;
    let step = input.step();
    if onsets.is_empty() {
        return Vec::new();
    }
    // Single-linkage clusters of onset positions on the cyclic ring.
    onsets.sort_by(|x, y| x.0.total_cmp(&y.0));
    let m = onsets.len();
    let gap = |k: usize| -> f64 {
        let a = onsets[k].0;
        let b = onsets[(k + 1) % m].0;
        if k + 1 == m { b + nf - a } else { b - a }
    };
    // Start after a gap wider than the link (if any).
    let start = (0..m).find(|&k| gap(k) > link).map(|k| (k + 1) % m);
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    match start {
        None => clusters.push((0..m).collect()),
        Some(s0) => {
            let mut cur = vec![s0];
            for q in 1..m {
                let k = (s0 + q) % m;
                let prev = (k + m - 1) % m;
                if gap(prev) > link {
                    clusters.push(std::mem::take(&mut cur));
                }
                cur.push(k);
            }
            clusters.push(cur);
        }
    }
    let center = point_center(ring);
    let mut out = Vec::new();
    for cl in clusters {
        // The cluster takes the onset of its longest line, the best
        // measured one; a mean over the members moves with each member
        // that a marginal test admits or rejects. Equal lengths are
        // decided by geometry, so that a mirrored ring takes the same one.
        let se = cl.iter().map(|&k| onsets[k].1).fold(0.0f64, f64::max);
        let best = cl
            .iter()
            .map(|&k| onsets[k])
            .max_by(|x, y| {
                cmp_by_strength(
                    (x.3, ring_at(ring, x.0)),
                    (y.3, ring_at(ring, y.0)),
                    center,
                )
            })
            .unwrap();
        let pos = best.0;
        let ev = vec![
            ("line_stroke", best.3 / input.stroke),
            ("line_rms_noise", best.4 / input.noise),
            ("onset_radius_stroke", best.2.abs() / input.stroke),
            ("se_px", se * step),
            ("lines", cl.len() as f64),
            ("join_power", power),
        ];
        out.push(Candidate {
            kind: CandidateKind::Tangent,
            pos,
            at: ring_at(ring, pos),
            alt: false,
            evidence: ev.clone(),
        });
        // Alternatives only where the uncertainty exceeds the softness.
        if se * step >= input.softness {
            for s in [-se, se] {
                let p = (pos + s).rem_euclid(nf);
                out.push(Candidate {
                    kind: CandidateKind::Tangent,
                    pos: p,
                    at: ring_at(ring, p),
                    alt: true,
                    evidence: ev.clone(),
                });
            }
        }
    }
    out
}

/// Points of equal turn in the gaps between the other candidates whose
/// turn is more than twice the Free spacing.
fn free(input: &RingInput, others: &[Candidate]) -> Vec<Candidate> {
    let ring = input.ring();
    let n = ring.len();
    let step = input.step();
    let sk = gaussian_smooth_closed(
        ring,
        (CURVATURE_SMOOTH_SOFTNESS * input.softness / step).max(0.5),
    );
    let turn = vertex_turns(&sk);
    let mut cum = Vec::with_capacity(2 * n + 1);
    cum.push(0.0);
    for k in 0..2 * n {
        cum.push(cum[k] + turn[k % n].abs());
    }
    let mut pos: Vec<f64> =
        others.iter().filter(|c| !c.alt).map(|c| c.pos).collect();
    pos.sort_by(f64::total_cmp);
    pos.dedup();
    let spacing = FREE_TURN_DEG.to_radians();
    let cum_at = |p: f64| {
        let i = p.floor() as usize;
        cum[i] + (cum[i + 1] - cum[i]) * (p - p.floor())
    };
    let gaps: Vec<(f64, f64)> = if pos.is_empty() {
        vec![(0.0, n as f64)]
    } else {
        (0..pos.len())
            .map(|i| {
                let a = pos[i];
                let mut b = pos[(i + 1) % pos.len()];
                if b <= a {
                    b += n as f64;
                }
                (a, b)
            })
            .collect()
    };
    let mut out = Vec::new();
    for (a, b) in gaps {
        let (ca, cb) = (cum_at(a), cum_at(b));
        let sweep = cb - ca;
        if sweep < 2.0 * spacing {
            continue;
        }
        let parts = (sweep / spacing).round() as usize;
        for q in 1..parts {
            let target = ca + sweep * q as f64 / parts as f64;
            // Invert the cumulative turn.
            let mut k = a.floor() as usize;
            while k + 1 < cum.len() - 1 && cum[k + 1] < target {
                k += 1;
            }
            let d = cum[k + 1] - cum[k];
            let p =
                k as f64 + if d > 0.0 { (target - cum[k]) / d } else { 0.0 };
            let p = p.rem_euclid(n as f64);
            out.push(Candidate {
                kind: CandidateKind::Free,
                pos: p,
                at: ring_at(ring, p),
                alt: false,
                evidence: vec![("gap_turn_deg", sweep.to_degrees())],
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::vectorize::fit::detect_structure;
    use crate::pipeline::vectorize::subpixel::extract_iso_contours;
    use image::GrayImage;

    /// A "D": a stem from x = 60 to 200 and a half disc of radius 150
    /// centred at (200, 200), with a spur at one stem corner,
    /// anti-aliased by 4 x 4 supersampling.
    fn d_shape(mirror: bool) -> GrayImage {
        let (w, h) = (420u32, 400u32);
        let inside = |x: f64, y: f64| {
            let x = if mirror { w as f64 - x } else { x };
            let stem =
                (60.0..=200.0).contains(&x) && (50.0..=350.0).contains(&y);
            let bowl = x >= 200.0 && (x - 200.0).hypot(y - 200.0) <= 150.0;
            // A spur at one stem corner, so that the shape has no mirror
            // symmetry of its own and the canonical start is unique.
            let spur = (30.0..=60.0).contains(&x) && (50.0..=80.0).contains(&y);
            stem || bowl || spur
        };
        GrayImage::from_fn(w, h, |x, y| {
            let mut c = 0;
            for i in 0..4 {
                for j in 0..4 {
                    let px = x as f64 + (i as f64 + 0.5) / 4.0;
                    let py = y as f64 + (j as f64 + 0.5) / 4.0;
                    c += inside(px, py) as u32;
                }
            }
            image::Luma([(255 - c * 255 / 16) as u8])
        })
    }

    fn candidates(img: &GrayImage) -> (Vec<Candidate>, u32) {
        let contours = extract_iso_contours(img, 127, false, 4.0);
        let scale = Scale::measure(img, 127, false, &contours, 1.0);
        let det = detect_structure(
            &contours[0],
            &crate::TraceOptions::default(),
            None,
            0.5,
        )
        .unwrap();
        let input =
            RingInput::new(&det, Vec::new(), &scale, scale.contours[0].noise);
        (generate(&input), img.width())
    }

    #[test]
    fn tangents_at_the_line_ends_and_mirror_invariant() {
        let (a, w) = candidates(&d_shape(false));
        let (b, _) = candidates(&d_shape(true));
        let own = |c: &&Candidate| {
            !matches!(
                c.kind,
                CandidateKind::Corner
                    | CandidateKind::RoundEnd
                    | CandidateKind::Free
            )
        };
        let a: Vec<&Candidate> = a.iter().filter(own).collect();
        let b: Vec<&Candidate> = b.iter().filter(own).collect();
        assert_eq!(a.len(), b.len());
        for c in &a {
            let mirrored = (w as f64 - c.at.0, c.at.1);
            assert!(
                b.iter().any(|d| d.kind == c.kind
                    && (d.at.0 - mirrored.0).hypot(d.at.1 - mirrored.1) < 0.5),
                "{c:?} has no mirror"
            );
        }
        // The tangent points of the bowl and the stem, (200, 50) and
        // (200, 350) in y-down image coordinates; the ring is y-up.
        let h = 400.0;
        for (x, y) in [(200.0, h - 50.0), (200.0, h - 350.0)] {
            assert!(
                a.iter().any(|c| c.kind == CandidateKind::Tangent
                    && (c.at.0 - x).hypot(c.at.1 - y) < 3.0),
                "no tangent near ({x}, {y})"
            );
        }
    }
}
