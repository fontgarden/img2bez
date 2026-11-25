// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Corner reconstruction: the position and the two tangents of a corner
//! from the two sections that meet there, measured outside the rounding
//! zone of the corner.
//!
//! # Rounding zone
//!
//! Two filters round every sharp corner of the source before the fitter
//! sees it:
//!
//! * The raster. Anti-aliasing, blur and resampling spread each ink edge
//!   over a transition of some width. The tracer measures that width on
//!   the image as the edge softness: the standard deviation (px) of the
//!   Gaussian whose edge has the same coverage slope
//!   (`refine::RasterTarget::edge_softness`). The iso-contour departs
//!   from the two edges of a corner only within the support of that
//!   kernel.
//! * The boundary smoothing of `plan_contour` (a Gaussian over the
//!   samples, with a sigma that grows on noisy boundaries). A smoothed
//!   sample is off its edge only when the kernel reaches a sample that
//!   the raster already moved.
//!
//! Both kernels are cut at [`GAUSSIAN_SUPPORT_SIGMAS`], so the zone has an
//! exact extent in samples ([`Rounding::raw_zone`] on the boundary before
//! smoothing, [`Rounding::smoothed_zone`] after it). No sample count is
//! tuned.
//!
//! # Mechanism
//!
//! For each corner split, each of the two adjacent sections gets an end
//! model: a least-squares polynomial in arc length through the samples of
//! the boundary before smoothing, outside the raw zone. A straight section
//! gets a line through all of its samples. A curved section gets a
//! parabola through a window of twice the smoothed zone next to the raw
//! zone, or a line when it is shorter than that window. The corner is the
//! intersection of the two models, and its tangents are the model
//! directions there.
//!
//! The corner is accepted when the boundary before smoothing is within
//! the distance that the raster can move a sharp corner of that turn
//! (`oracle::corner_retreat`) plus the resolution of the boundary samples.
//! A larger distance means the source has a drawn round there, and the
//! corner stays on the smoothed boundary. The plan makes the same
//! measurement on the corner candidates that it finds only with the
//! detection windows widened by the edge softness
//! ([`retain_sharp_corners`]), so a tight curve in a soft raster gets no
//! corner split.
//!
//! Fallbacks:
//! * A section with less support outside the zone than the distance to
//!   extrapolate has no model (a serif tip, a short edge between two
//!   corners). With one model, the corner is the boundary vertex before
//!   smoothing projected on that model. With no model, it is that vertex.
//! * Models that do not meet within their support (near-parallel ends,
//!   a hairpin) count as no model for both sections.

use kurbo::{Point, Vec2};

use super::{ContourPlan, SAMPLE_SPACING, Split, SplitKind, vertex_turns};
use crate::pipeline::vectorize::oracle::corner_retreat;

/// Both Gaussian kernels (boundary smoothing here, edge softness in the
/// raster model) are cut at this many standard deviations.
pub(in crate::pipeline::vectorize) const GAUSSIAN_SUPPORT_SIGMAS: f64 = 3.0;

/// The two filters that round a sharp corner (see the module docs).
#[derive(Debug, Clone, Copy)]
pub(in crate::pipeline::vectorize) struct Rounding {
    /// Sigma (samples) of the boundary smoothing that the plan settled on.
    pub(in crate::pipeline::vectorize) smooth_sigma: f64,
    /// Edge softness of the raster (px); 0 for a boundary with no raster.
    pub(in crate::pipeline::vectorize) edge_sigma: f64,
}

impl Rounding {
    /// Standard deviation (samples) of the two filters together, over
    /// which the turn of a sharp corner is spread on the smoothed
    /// boundary.
    pub(super) fn turn_sigma(&self) -> f64 {
        self.smooth_sigma.hypot(self.edge_sigma / SAMPLE_SPACING)
    }

    /// Samples on each side of a corner where the boundary before
    /// smoothing is off the edges of the corner: the support of the edge
    /// kernel, plus one sample because the corner index is a whole sample.
    pub(super) fn raw_zone(&self) -> usize {
        (GAUSSIAN_SUPPORT_SIGMAS * self.edge_sigma / SAMPLE_SPACING).ceil()
            as usize
            + 1
    }

    /// Samples on each side of a corner where the smoothed boundary is off
    /// the edges: the raw zone widened by the support of the smoothing.
    pub(in crate::pipeline::vectorize) fn smoothed_zone(&self) -> usize {
        self.raw_zone()
            + (GAUSSIAN_SUPPORT_SIGMAS * self.smooth_sigma).ceil() as usize
    }

    /// Largest distance (px) between an accepted reconstructed corner of
    /// the given turn and the boundary before smoothing: the raster
    /// retreat plus the resolution of the boundary samples. The boundary
    /// is a polyline with vertices one sample spacing apart, so it is off
    /// a vertex by up to half the spacing. It also cannot follow a wedge
    /// that is narrower than the spacing, and a wedge that turns by `t`
    /// has that width at `spacing / 2 * tan(t / 2)` from its vertex. The
    /// wedge term is cut where `corner_retreat` is cut.
    pub(super) fn corner_reach(&self, turn: f64) -> f64 {
        let half = (turn.abs() / 2.0).min(std::f64::consts::FRAC_PI_2);
        let wedge = half.tan().clamp(1.0, GAUSSIAN_SUPPORT_SIGMAS);
        corner_retreat(self.edge_sigma, turn) + 0.5 * SAMPLE_SPACING * wedge
    }
}

/// A reconstructed corner.
#[derive(Debug, Clone, Copy)]
pub(in crate::pipeline::vectorize) struct CornerFit {
    pub(in crate::pipeline::vectorize) point: Point,
    /// Unit travel direction of the previous section where it arrives at
    /// the corner; `None` when that section has no end model.
    pub(in crate::pipeline::vectorize) arriving: Option<Vec2>,
    /// Unit travel direction of the next section where it leaves the
    /// corner; `None` when that section has no end model.
    pub(in crate::pipeline::vectorize) leaving: Option<Vec2>,
}

/// A polynomial `p(u)` of degree 1 or 2 through the boundary samples of
/// one section end; `u` is the sample count from the corner split into
/// the section.
struct EndModel {
    /// Mean of `u` over the fitted samples.
    center: f64,
    c0: Vec2,
    c1: Vec2,
    c2: Vec2,
    /// First fitted `u` and the number of sample steps fitted.
    start: f64,
    support: f64,
}

impl EndModel {
    fn eval(&self, u: f64) -> Point {
        let t = u - self.center;
        (self.c0 + self.c1 * t + self.c2 * (t * t)).to_point()
    }

    fn deriv(&self, u: f64) -> Vec2 {
        self.c1 + self.c2 * (2.0 * (u - self.center))
    }

    /// Least squares over the samples `lo..=hi` counted from sample
    /// `corner` (forward or backward along the cyclic boundary).
    fn fit(
        boundary: &[(f64, f64)],
        corner: usize,
        forward: bool,
        lo: usize,
        hi: usize,
        degree: usize,
    ) -> Self {
        let n = boundary.len();
        let at = |u: usize| -> Vec2 {
            let i = if forward {
                (corner + u) % n
            } else {
                (corner + n - u % n) % n
            };
            Vec2::new(boundary[i].0, boundary[i].1)
        };
        let count = (hi - lo + 1) as f64;
        let center = (lo + hi) as f64 / 2.0;
        let (mut s2, mut s4) = (0.0, 0.0);
        let (mut m0, mut m1, mut m2) = (Vec2::ZERO, Vec2::ZERO, Vec2::ZERO);
        for u in lo..=hi {
            let t = u as f64 - center;
            let p = at(u);
            s2 += t * t;
            s4 += t * t * t * t;
            m0 += p;
            m1 += p * t;
            m2 += p * (t * t);
        }
        // The samples are symmetric about `center`, so the odd moments
        // are zero and the linear term separates from the other two.
        let c1 = m1 / s2;
        let det = count * s4 - s2 * s2;
        let (c0, c2) = if degree == 2 && det.abs() > 1e-9 {
            ((m0 * s4 - m2 * s2) / det, (m2 * count - m0 * s2) / det)
        } else {
            (m0 / count, Vec2::ZERO)
        };
        Self {
            center,
            c0,
            c1,
            c2,
            start: lo as f64,
            support: (hi - lo) as f64,
        }
    }

    /// The end model of the section that starts at sample `corner` and
    /// runs `len` samples forward (or backward) to its far split; `None`
    /// when the section has too little support outside the zones.
    fn of_section(
        boundary: &[(f64, f64)],
        rounding: &Rounding,
        corner: usize,
        forward: bool,
        len: usize,
        far_is_corner: bool,
        is_line: bool,
    ) -> Option<Self> {
        let lo = rounding.raw_zone();
        let hi = len.checked_sub(if far_is_corner { lo } else { 0 })?;
        // The support must be at least as long as the distance from its
        // first sample to the corner, or the extrapolation amplifies the
        // sample noise.
        if hi < 2 * lo {
            return None;
        }
        let window = 2 * rounding.smoothed_zone();
        Some(if is_line {
            Self::fit(boundary, corner, forward, lo, hi, 1)
        } else if hi - lo >= window {
            Self::fit(boundary, corner, forward, lo, lo + window, 2)
        } else {
            Self::fit(boundary, corner, forward, lo, hi, 1)
        })
    }

    /// `u` is past the far end of the reach of the model: farther before
    /// its fitted samples than they are long.
    fn beyond_reach(&self, u: f64) -> bool {
        u < self.start - self.support
    }
}

/// Why two end models have no meeting point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Miss {
    /// The ends are parallel, or they meet farther away than the models
    /// reach. A sharp corner that the raster rounded is not that far.
    Beyond,
    /// The iteration ended among the fitted samples or did not settle:
    /// the corner split is not where the sections meet.
    Unsettled,
}

/// Parameters `(u, v)` where the two models meet, by Newton iteration
/// from the corner split.
fn meet(a: &EndModel, b: &EndModel) -> Result<(f64, f64), Miss> {
    let (mut u, mut v) = (0.0f64, 0.0f64);
    for _ in 0..12 {
        let r = b.eval(v) - a.eval(u);
        let (da, db) = (a.deriv(u), b.deriv(v));
        // a(u + du) = b(v + dv): du * da - dv * db = r.
        let det = db.cross(da);
        if det.abs() < 1e-9 * da.hypot() * db.hypot() {
            return Err(Miss::Beyond);
        }
        let du = db.cross(r) / det;
        let dv = da.cross(r) / det;
        u += du;
        v += dv;
        if a.beyond_reach(u) || b.beyond_reach(v) {
            return Err(Miss::Beyond);
        }
        // The models hold only before their fitted samples.
        if !(u <= a.start && v <= b.start) {
            return Err(Miss::Unsettled);
        }
        if du.abs() + dv.abs() < 1e-9 {
            return Ok((u, v));
        }
    }
    Err(Miss::Unsettled)
}

/// Distance from `p` to the polyline through the boundary samples within
/// `half` samples of sample `center`.
pub(super) fn distance_to_boundary(
    boundary: &[(f64, f64)],
    center: usize,
    half: usize,
    p: Point,
) -> f64 {
    let n = boundary.len();
    let at = |k: usize| {
        let (x, y) = boundary[(center + n - half % n + k) % n];
        Point::new(x, y)
    };
    let mut best = f64::INFINITY;
    for k in 0..(2 * half).min(n) {
        let (a, b) = (at(k), at(k + 1));
        let ab = b - a;
        let t = if ab.hypot2() < 1e-18 {
            0.0
        } else {
            ((p - a).dot(ab) / ab.hypot2()).clamp(0.0, 1.0)
        };
        best = best.min((p - (a + ab * t)).hypot());
    }
    best
}

/// The corner candidates that the boundary shows to be sharp corners or
/// cannot measure. `candidates` are sample indices in ascending order:
/// the candidates that the detection finds only with the windows widened
/// by the edge softness. `fixed` are the corners that the detection finds
/// without that; they stay, and they end the stretches that the
/// candidates are measured with.
///
/// Candidates closer to each other than the support of two edge kernels
/// are one feature for the raster: it cannot resolve them. Each such
/// group, and each single candidate, is measured with the end models of
/// the two stretches of the boundary next to it, up to the neighboring
/// groups and fixed corners:
///
/// * The models meet farther from the boundary than the raster can move
///   a sharp corner of that turn, or they do not meet within their reach:
///   a drawn round. The group gets no corner.
/// * The models meet within that distance and turn by less than
///   `corner_deg` there (the turn above which the caller counts a vertex
///   as a corner): one smooth curve through the group. No corner.
/// * The models meet within that distance with a larger turn: one sharp
///   corner. The group keeps the candidate nearest to that point.
/// * A stretch is too short for a model, or the iteration does not
///   settle: the group cannot be measured, and all of its candidates stay.
pub(super) fn retain_sharp_corners(
    candidates: Vec<usize>,
    fixed: &[usize],
    boundary: &[(f64, f64)],
    rounding: &Rounding,
    corner_deg: f64,
) -> Vec<usize> {
    let n = boundary.len();
    let m = candidates.len();
    if m == 0 {
        return candidates;
    }
    let debug = std::env::var("IMG2BEZ_DEBUG_CORNERS").is_ok();
    let zone = rounding.smoothed_zone();
    let kernel = (GAUSSIAN_SUPPORT_SIGMAS * rounding.edge_sigma
        / SAMPLE_SPACING)
        .ceil() as usize;
    let span = |from: usize, to: usize| {
        let d = (to + n - from) % n;
        if d == 0 { n } else { d }
    };
    // Groups as (first, last) positions in `candidates`, cyclic: start
    // after a gap that separates two groups.
    let joined = |k: usize| {
        m > 1 && span(candidates[k], candidates[(k + 1) % m]) < 2 * kernel
    };
    let Some(start) = (0..m).find(|&k| !joined((k + m - 1) % m)) else {
        // Every candidate joins the next one around the whole contour:
        // there is no stretch to measure from.
        return candidates;
    };
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut first = start;
    for step in 0..m {
        let k = (start + step) % m;
        if !joined(k) {
            groups.push((first, k));
            first = (k + 1) % m;
        }
    }
    let mut keep = vec![true; m];
    for (gi, &(first, last)) in groups.iter().enumerate() {
        let (c_first, c_last) = (candidates[first], candidates[last]);
        let own = if first == last {
            0
        } else {
            span(c_first, c_last)
        };
        // The stretches end at the nearest fixed corner or candidate of
        // another group on each side.
        let others = groups
            .iter()
            .enumerate()
            .filter(|&(gj, _)| gj != gi)
            .flat_map(|(_, &(f, l))| [candidates[f], candidates[l]])
            .chain(fixed.iter().copied());
        let (mut back_len, mut ahead_len) = (n - own, n - own);
        for limit in others {
            back_len = back_len.min(span(limit, c_first));
            ahead_len = ahead_len.min(span(c_last, limit));
        }
        let back = EndModel::of_section(
            boundary, rounding, c_first, false, back_len, true, false,
        );
        let ahead = EndModel::of_section(
            boundary, rounding, c_last, true, ahead_len, true, false,
        );
        let (Some(a), Some(b)) = (&back, &ahead) else {
            continue;
        };
        let members = (0..=(last + m - first) % m).map(|t| (first + t) % m);
        let (u, v) = match meet(a, b) {
            Ok(uv) => uv,
            Err(Miss::Beyond) => {
                if debug {
                    eprintln!(
                        "    corner-cand[{c_first}..{c_last}] ends do not \
                         meet -> drawn round"
                    );
                }
                members.for_each(|k| keep[k] = false);
                continue;
            }
            Err(Miss::Unsettled) => continue,
        };
        let point = a.eval(u);
        let (arriving, leaving) = (-a.deriv(u), b.deriv(v));
        let turn = arriving.cross(leaving).atan2(arriving.dot(leaving));
        let middle = (c_first + own / 2) % n;
        let gap = distance_to_boundary(boundary, middle, zone + own, point);
        let reach = rounding.corner_reach(turn.abs());
        let smooth = turn.abs() < corner_deg.to_radians();
        if gap > reach || smooth {
            if debug {
                eprintln!(
                    "    corner-cand[{c_first}..{c_last}] turn={:.1}° \
                     gap={gap:.2} reach={reach:.2} -> {}",
                    turn.to_degrees(),
                    if smooth {
                        "smooth curve"
                    } else {
                        "drawn round"
                    }
                );
            }
            members.for_each(|k| keep[k] = false);
        } else if first != last {
            let distance = |k: usize| {
                let (x, y) = boundary[candidates[k]];
                (Point::new(x, y) - point).hypot()
            };
            let nearest = members
                .clone()
                .min_by(|&p, &q| distance(p).total_cmp(&distance(q)))
                .unwrap_or(first);
            members.for_each(|k| keep[k] = k == nearest);
        }
    }
    candidates
        .into_iter()
        .zip(keep)
        .filter_map(|(c, k)| k.then_some(c))
        .collect()
}

/// Reconstruct every corner split in `splits`, the splits that the
/// boundary of `plan` is fitted with (see the module docs). `is_line[i]`
/// says whether the section from split `i` to split `i + 1` is fitted as
/// a line. The result has one entry per split: `None` for a
/// split that is not a corner, and for a corner that stays on the smoothed
/// boundary.
pub(in crate::pipeline::vectorize) fn reconstruct_corners(
    plan: &ContourPlan,
    splits: &[Split],
    is_line: &[bool],
) -> Vec<Option<CornerFit>> {
    let n = plan.smoothed.len();
    let ns = splits.len();
    let debug = std::env::var("IMG2BEZ_DEBUG_CORNERS").is_ok();
    let section_len = |si: usize| {
        let d = (splits[(si + 1) % ns].idx + n - splits[si].idx) % n;
        if d == 0 { n } else { d }
    };
    let zone = plan.rounding.smoothed_zone();
    let mut turns: Option<Vec<f64>> = None;
    (0..ns)
        .map(|si| {
            let split = splits[si];
            if split.kind != SplitKind::Corner {
                return None;
            }
            if let Some((_, fit)) =
                plan.cap_corners.iter().find(|(i, _)| *i == split.idx)
            {
                return Some(*fit);
            }
            let prev = (si + ns - 1) % ns;
            let c = split.idx;
            let raw = Point::new(plan.boundary[c].0, plan.boundary[c].1);
            let back = EndModel::of_section(
                &plan.boundary,
                &plan.rounding,
                c,
                false,
                section_len(prev),
                splits[prev].kind == SplitKind::Corner,
                is_line[prev],
            );
            let ahead = EndModel::of_section(
                &plan.boundary,
                &plan.rounding,
                c,
                true,
                section_len(si),
                splits[(si + 1) % ns].kind == SplitKind::Corner,
                is_line[si],
            );
            let met = match (&back, &ahead) {
                (Some(a), Some(b)) => meet(a, b).ok().map(|uv| (a, b, uv)),
                _ => None,
            };
            let fit = if let Some((a, b, (u, v))) = met {
                // The backward model runs against the travel direction.
                let (arriving, leaving) =
                    (-a.deriv(u).normalize(), b.deriv(v).normalize());
                let turn = arriving.cross(leaving).atan2(arriving.dot(leaving));
                (a.eval(u), Some(arriving), Some(leaving), turn.abs())
            } else {
                // Without two models that meet, the turn comes from the
                // smoothed boundary across the zone.
                let turns =
                    turns.get_or_insert_with(|| vertex_turns(&plan.smoothed));
                let turn: f64 = (0..=2 * zone)
                    .map(|k| turns[(c + n - zone % n + k) % n])
                    .sum();
                let project = |m: &EndModel| {
                    let d = m.deriv(0.0);
                    let u = (raw - m.eval(0.0)).dot(d) / d.hypot2().max(1e-18);
                    (m.eval(u), d.normalize())
                };
                match (&back, &ahead) {
                    (Some(a), None) => {
                        let (p, d) = project(a);
                        (p, Some(-d), None, turn.abs())
                    }
                    (None, Some(b)) => {
                        let (p, d) = project(b);
                        (p, None, Some(d), turn.abs())
                    }
                    _ => (raw, None, None, turn.abs()),
                }
            };
            let (point, arriving, leaving, turn) = fit;
            let gap = distance_to_boundary(&plan.boundary, c, zone, point);
            let reach = plan.rounding.corner_reach(turn);
            if debug {
                let (sx, sy) = plan.smoothed[c];
                eprintln!(
                    "    corner[{c}] smoothed=({sx:.2},{sy:.2}) \
                     models=({},{}) point=({:.2},{:.2}) turn={:.1}° \
                     gap={gap:.2} reach={reach:.2} -> {}",
                    back.is_some(),
                    ahead.is_some(),
                    point.x,
                    point.y,
                    turn.to_degrees(),
                    if gap <= reach { "RECONSTRUCT" } else { "keep" }
                );
            }
            (gap <= reach).then_some(CornerFit {
                point,
                arriving,
                leaving,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIDE: f64 = 200.0;

    /// A square with corners of radius `r`, one sample per pixel, and the
    /// sample index at the middle of every corner.
    fn square(r: f64) -> (Vec<(f64, f64)>, Vec<usize>) {
        let mut points = Vec::new();
        let mut corners = Vec::new();
        // Each side runs from the end of one corner to the start of the
        // next; the corner follows it.
        let dirs = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];
        let starts = [(0.0, 0.0), (SIDE, 0.0), (SIDE, SIDE), (0.0, SIDE)];
        for k in 0..4 {
            let (dx, dy) = dirs[k];
            let (nx, ny) = dirs[(k + 1) % 4];
            let (sx, sy) = starts[k];
            let steps = (SIDE - 2.0 * r).round() as usize;
            for i in 0..steps {
                let t = r + i as f64;
                points.push((sx + dx * t, sy + dy * t));
            }
            // The corner at the end of this side, with its center `r`
            // from both sides.
            let (ex, ey) = (sx + dx * SIDE, sy + dy * SIDE);
            let (cx, cy) = (ex - dx * r + nx * r, ey - dy * r + ny * r);
            let arc = (r * std::f64::consts::FRAC_PI_2).round() as usize;
            corners.push(points.len() + arc / 2);
            for i in 0..arc.max(1) {
                let a =
                    i as f64 / arc.max(1) as f64 * std::f64::consts::FRAC_PI_2;
                points.push((
                    cx + r * (dx * a.sin() - nx * a.cos()),
                    cy + r * (dy * a.sin() - ny * a.cos()),
                ));
            }
        }
        (points, corners)
    }

    #[test]
    fn zone_follows_both_filters() {
        let exact = Rounding {
            smooth_sigma: 1.2,
            edge_sigma: 0.0,
        };
        assert_eq!((exact.raw_zone(), exact.smoothed_zone()), (1, 5));
        let blurred = Rounding {
            smooth_sigma: 1.2,
            edge_sigma: 6.0,
        };
        assert_eq!((blurred.raw_zone(), blurred.smoothed_zone()), (19, 23));
    }

    #[test]
    fn sharp_corners_stay_and_drawn_rounds_go() {
        let rounding = Rounding {
            smooth_sigma: 1.2,
            edge_sigma: 0.5,
        };
        let (sharp, corners) = square(0.0);
        assert_eq!(
            retain_sharp_corners(corners.clone(), &[], &sharp, &rounding, 12.0),
            corners
        );
        let (round, middles) = square(20.0);
        assert!(
            retain_sharp_corners(middles, &[], &round, &rounding, 12.0)
                .is_empty()
        );
    }

    #[test]
    fn a_round_within_the_edge_softness_is_a_sharp_corner() {
        // The raster moves a right-angle corner by 0.8 times the edge
        // softness. A round of radius 6 px leaves a gap of 2.5 px at the
        // corner: drawn at a softness of 0.5 px, raster rounding at 4 px.
        let (round, middles) = square(6.0);
        let soft = Rounding {
            smooth_sigma: 1.2,
            edge_sigma: 4.0,
        };
        assert_eq!(
            retain_sharp_corners(middles.clone(), &[], &round, &soft, 12.0),
            middles
        );
        let crisp = Rounding {
            smooth_sigma: 1.2,
            edge_sigma: 0.5,
        };
        assert!(
            retain_sharp_corners(middles, &[], &round, &crisp, 12.0).is_empty()
        );
    }

    #[test]
    fn sliver_collapse_makes_the_same_decision() {
        // The fitted outline of `square(6.0)`: four lines and four quarter
        // circles. `collapse_corner_slivers` replaces the circles with
        // sharp corners exactly where `retain_sharp_corners` keeps the
        // corners: at a softness of 4 px, not at 0.5 px.
        const R: f64 = 6.0;
        let (boundary, _) = square(R);
        let k = R * 0.552_284_749_830_793_6;
        let dirs = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];
        let starts = [(0.0, 0.0), (SIDE, 0.0), (SIDE, SIDE), (0.0, SIDE)];
        let mut segs = Vec::new();
        for side in 0..4 {
            let d = Vec2::new(dirs[side].0, dirs[side].1);
            let e = Vec2::new(dirs[(side + 1) % 4].0, dirs[(side + 1) % 4].1);
            let s = Point::new(starts[side].0, starts[side].1);
            let a = s + d * R;
            let b = s + d * (SIDE - R);
            segs.push(crate::model::geom::line_seg(a, b));
            let c = s + d * SIDE + e * R;
            segs.push([b, b + d * k, c - e * k, c]);
        }
        let contour = super::super::FittedContour {
            is_line: (0..8).map(|i| i % 2 == 0).collect(),
            joint_kind: vec![SplitKind::Corner; 8],
            segs,
        };
        let collapsed = |edge_sigma: f64| {
            let plan = ContourPlan {
                smoothed: boundary.clone(),
                boundary: boundary.clone(),
                rounding: Rounding {
                    smooth_sigma: 1.2,
                    edge_sigma,
                },
                splits: Vec::new(),
                cap_corners: Vec::new(),
                line_sections: Vec::new(),
            };
            super::super::finish::collapse_corner_slivers(
                contour.clone(),
                &plan,
            )
            .segs
            .len()
        };
        assert_eq!(collapsed(4.0), 4);
        assert_eq!(collapsed(0.5), 8);
    }
}
