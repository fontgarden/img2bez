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
//! zone. The corner is the intersection of the two models, and its
//! tangents are the model directions there.
//!
//! The corner is accepted when the boundary before smoothing is within
//! the distance that the raster can move a sharp corner of that turn
//! (`oracle::corner_retreat`) plus the resolution of the boundary samples.
//! A larger distance means the source has a drawn round there, and the
//! corner stays on the smoothed boundary as before.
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
    /// retreat plus half the sample spacing (the boundary is a polyline
    /// with vertices at that spacing).
    fn corner_reach(&self, turn: f64) -> f64 {
        corner_retreat(self.edge_sigma, turn) + 0.5 * SAMPLE_SPACING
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
        plan: &ContourPlan,
        corner: usize,
        forward: bool,
        len: usize,
        far_is_corner: bool,
        is_line: bool,
    ) -> Option<Self> {
        let lo = plan.rounding.raw_zone();
        let hi = len.checked_sub(if far_is_corner { lo } else { 0 })?;
        // The support must be at least as long as the distance from its
        // first sample to the corner, or the extrapolation amplifies the
        // sample noise.
        if hi < 2 * lo {
            return None;
        }
        let window = 2 * plan.rounding.smoothed_zone();
        Some(if is_line {
            Self::fit(&plan.boundary, corner, forward, lo, hi, 1)
        } else if hi - lo >= window {
            Self::fit(&plan.boundary, corner, forward, lo, lo + window, 2)
        } else {
            Self::fit(&plan.boundary, corner, forward, lo, hi, 1)
        })
    }

    /// `u` is where the model may meet the other section: before its
    /// fitted samples, and not farther from them than they are long.
    fn in_reach(&self, u: f64) -> bool {
        u <= self.start && u >= self.start - self.support
    }
}

/// Parameters `(u, v)` where the two models meet, by Newton iteration
/// from the corner split.
fn meet(a: &EndModel, b: &EndModel) -> Option<(f64, f64)> {
    let (mut u, mut v) = (0.0f64, 0.0f64);
    for _ in 0..12 {
        let r = b.eval(v) - a.eval(u);
        let (da, db) = (a.deriv(u), b.deriv(v));
        // a(u + du) = b(v + dv): du * da - dv * db = r.
        let det = db.cross(da);
        if det.abs() < 1e-9 * da.hypot() * db.hypot() {
            return None;
        }
        let du = db.cross(r) / det;
        let dv = da.cross(r) / det;
        u += du;
        v += dv;
        if !(a.in_reach(u) && b.in_reach(v)) {
            return None;
        }
        if du.abs() + dv.abs() < 1e-9 {
            return Some((u, v));
        }
    }
    None
}

/// Distance from `p` to the polyline through the boundary samples within
/// `half` samples of sample `center`.
fn distance_to_boundary(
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
            let prev = (si + ns - 1) % ns;
            let c = split.idx;
            let raw = Point::new(plan.boundary[c].0, plan.boundary[c].1);
            let back = EndModel::of_section(
                plan,
                c,
                false,
                section_len(prev),
                splits[prev].kind == SplitKind::Corner,
                is_line[prev],
            );
            let ahead = EndModel::of_section(
                plan,
                c,
                true,
                section_len(si),
                splits[(si + 1) % ns].kind == SplitKind::Corner,
                is_line[si],
            );
            let met = match (&back, &ahead) {
                (Some(a), Some(b)) => meet(a, b).map(|uv| (a, b, uv)),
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
