// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Pass driver: the one place where every geometry pass after section
//! fitting runs. A pass is a function from the outline of one contour to
//! a proposed outline. The driver knows the pass name and holds the state
//! before and after the pass. It accepts the proposal only where the
//! proposal stays within the deviation budget of the raw source boundary
//! (the source guard), and it can record the source deviation of every
//! pass (see `super::oracle`).
//!
//! One [`PassDriver`] belongs to one contour. It runs the fit and refine
//! passes on the pixel-space [`FittedContour`] and then, through
//! [`run_paths`], the cleanup passes on the font-unit path. Section fitting
//! supplies the initial node identities. The driver owns them from then on
//! and updates them against the accepted geometry after each edit.
//!
//! # Budget
//!
//! The budget is a distance (source pixels) for every piece of the raw
//! source boundary:
//!
//! ```text
//! budget(s) = max(deviation at s when the contour entered the passes,
//!                 section fit tolerance)
//! ```
//!
//! The section fit tolerance is the distance at which the fitter accepts
//! a section (the fit accuracy in pixels times
//! `fit::CONSTRAINED_FIT_TOLERANCE_FACTOR`). A pass may put the curve
//! where a fit could have put it, or leave it as far from the source as
//! it already was at that place: the passes have the same limit as the
//! fitter, not a second one. A deviation of size `d` at one place counts
//! for the boundary within arc length `d` of that place. An outline is
//! within the budget when every outline point is within the budget of its
//! nearest source piece, and every source point is within its budget of
//! the outline.
//!
//! # Corners
//!
//! The raster rounds every sharp corner of the source, so the raw source
//! boundary is not where the source corner was: it retreats from a corner
//! that turns by `t` by up to `oracle::corner_retreat(edge softness, t)`,
//! within the support of the edge kernel around the corner. An outline
//! with a corner joint is the sharp shape that this rounding came from,
//! so the budget of the source pieces near a corner joint of the judged
//! outline is at least
//!
//! ```text
//! section fit tolerance + corner_retreat(edge softness, turn of the joint)
//! ```
//!
//! The rule reads the edge softness that the tracer measured on the image
//! and the turn of the joint in the outline. It has no list of passes or
//! corners: a smooth joint has no turn and gets no allowance, and a
//! boundary with no raster has no softness.
//!
//! A pass with [`Acceptance::Required`] makes the outline valid for the
//! output format (contour direction, grid coordinates). The driver always
//! accepts it, and the budget takes the deviation of the outline after
//! that pass. All other passes are proposals under the one rule above.
//!
//! # Granularity
//!
//! The driver compares the outline before and after a pass. Segments that
//! are the same in both divide the change into runs. So does a line that
//! only moved its end points along itself: each of its ends goes with the
//! run on that side. A run that keeps its segment count divides again, by
//! joint ([`Acceptance::PerJoint`]: an on-curve point with its two
//! handles) or by segment ([`Acceptance::PerSegment`]: the two handles of
//! a segment, and both segments at a moved on-curve point). A run that
//! changes the segment count is one unit. The driver reverts only the
//! units where the outline leaves the budget; the outline keeps its state
//! before the pass there.
//!
//! # Paths without the guard
//!
//! The joint masters path (`super::joint`), the SmoothG2 mode and the
//! cleanup passes of a signed field (`crate::trace_sdf`) run without a
//! source boundary: every proposal is accepted there.
//! `IMG2BEZ_DEBUG_NO_GUARD=1` disables the guard everywhere.

pub(crate) use super::fit::caps::CapPass;
use std::sync::OnceLock;

use kurbo::{BezPath, PathEl, Point};

use super::fit::{FittedContour, GAUSSIAN_SUPPORT_SIGMAS, Split};
use super::nodes::{
    self, ContourTags, Node, NodeKind, Origin, PassEdits, StructureLedger,
};
use super::oracle::{
    self, ContourLedger, SegmentGrid, SourceOracle, corner_retreat,
};
use crate::model::geom::line_seg;

/// Slack on the budget comparison (px), for the rounding error between
/// the same geometry measured in pixel space and in font-unit space, and
/// largest gap (path units) that `ClosePath` closes without a line.
const COMPARE_EPS: f64 = 1e-9;

/// False when `IMG2BEZ_DEBUG_NO_GUARD` is set to a value other than `0`.
/// Read once per process.
fn guard_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("IMG2BEZ_DEBUG_NO_GUARD")
            .is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// How the driver accepts the result of a pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Acceptance {
    /// A proposal. Where the segment count is kept, the unit of rejection
    /// is an on-curve point with its two handles.
    PerJoint,
    /// A proposal. Where the segment count is kept, the unit of rejection
    /// is a segment (its two handles); a moved on-curve point joins its
    /// two segments into one unit.
    PerSegment,
    /// Required by the output format; always accepted.
    Required,
}

/// The segments of one closed contour.
#[derive(Clone, PartialEq)]
struct Shape {
    /// Lines hold their end points in elements 0 and 3.
    segs: Vec<[Point; 4]>,
    is_line: Vec<bool>,
    /// The path closed with `ClosePath` alone, without a final `LineTo`.
    implicit_close: bool,
}

impl Shape {
    fn from_fitted(contour: &FittedContour) -> Self {
        Self {
            segs: contour.segs.clone(),
            is_line: contour.is_line.clone(),
            implicit_close: false,
        }
    }

    /// The segments of a path that is one closed contour of lines and
    /// cubics; `None` for any other path.
    fn from_path(path: &BezPath) -> Option<Self> {
        let mut segs = Vec::new();
        let mut is_line = Vec::new();
        let mut start: Option<Point> = None;
        let mut at = Point::ZERO;
        let mut closed = false;
        let mut implicit_close = false;
        for el in path.elements() {
            if closed {
                return None;
            }
            match *el {
                PathEl::MoveTo(p) => {
                    if start.is_some() {
                        return None;
                    }
                    start = Some(p);
                    at = p;
                }
                PathEl::LineTo(p) => {
                    start?;
                    segs.push(line_seg(at, p));
                    is_line.push(true);
                    at = p;
                }
                PathEl::CurveTo(c1, c2, p) => {
                    start?;
                    segs.push([at, c1, c2, p]);
                    is_line.push(false);
                    at = p;
                }
                PathEl::QuadTo(..) => return None,
                PathEl::ClosePath => {
                    let s = start?;
                    if (at - s).hypot() > COMPARE_EPS {
                        segs.push(line_seg(at, s));
                        is_line.push(true);
                        implicit_close = true;
                    }
                    closed = true;
                }
            }
        }
        (closed && !segs.is_empty()).then_some(Self {
            segs,
            is_line,
            implicit_close,
        })
    }

    fn to_path(&self) -> BezPath {
        let mut path = BezPath::new();
        let n = self.segs.len();
        if n == 0 {
            return path;
        }
        path.move_to(self.segs[0][0]);
        for (i, seg) in self.segs.iter().enumerate() {
            if self.is_line[i] {
                if !(self.implicit_close && i + 1 == n) {
                    path.line_to(seg[3]);
                }
            } else {
                path.curve_to(seg[1], seg[2], seg[3]);
            }
        }
        path.push(PathEl::ClosePath);
        path
    }

    /// Segment `i` of `self` and segment `j` of `other` are lines on the
    /// same infinite line, in the same direction, and they overlap: one
    /// is the other with its end points moved along the line.
    fn same_line(&self, i: usize, other: &Self, j: usize) -> bool {
        if !(self.is_line[i] && other.is_line[j]) {
            return false;
        }
        let (a0, a1) = (self.segs[i][0], self.segs[i][3]);
        let (b0, b1) = (other.segs[j][0], other.segs[j][3]);
        let (da, db) = (a1 - a0, b1 - b0);
        let (la, lb) = (da.hypot(), db.hypot());
        if la <= 0.0 || lb <= 0.0 || da.dot(db) <= 0.0 {
            return false;
        }
        let u = da / la;
        let slack = COMPARE_EPS * (1.0 + la + lb);
        let (t0, t1) = ((b0 - a0).dot(u), (b1 - a0).dot(u));
        u.cross(b0 - a0).abs() <= slack
            && u.cross(b1 - a0).abs() <= slack
            && t0.max(0.0) < t1.min(la)
    }

    /// Segment `i` of `self` is the same curve as segment `j` of `other`.
    fn same(&self, i: usize, other: &Self, j: usize) -> bool {
        let (a, b) = (&self.segs[i], &other.segs[j]);
        self.is_line[i] == other.is_line[j]
            && a[0] == b[0]
            && a[3] == b[3]
            && (self.is_line[i] || (a[1] == b[1] && a[2] == b[2]))
    }
}

/// Smallest-label union of two members of a label array.
fn union(labels: &mut [usize], a: usize, b: usize) {
    let (la, lb) = (labels[a], labels[b]);
    if la != lb {
        let (keep, drop) = (la.min(lb), la.max(lb));
        for l in labels.iter_mut() {
            if *l == drop {
                *l = keep;
            }
        }
    }
}

/// How one run of changed segments divides into units of rejection.
enum RunUnits {
    /// The whole run is one unit.
    Whole(usize),
    /// Same segment count: the unit of every segment of the run.
    Segments(Vec<usize>),
    /// Same segment count: the unit of every joint of the run (`None` for
    /// a joint that did not change). Joint `t` is the start of segment
    /// `t`. An open run has one more joint than segments; a `cyclic` run
    /// (the whole contour) has as many.
    Joints {
        nodes: Vec<Option<usize>>,
        cyclic: bool,
    },
}

/// A run of changed segments between two segments that did not change.
struct Run {
    /// First segment and segment count in the outline after the pass.
    a0: usize,
    la: usize,
    /// First segment and segment count in the outline before the pass.
    b0: usize,
    lb: usize,
    units: RunUnits,
}

/// The difference between the outline before and after a pass.
struct Diff {
    /// Segments present in both outlines, as (index after, index before),
    /// in the order of the outline after the pass.
    anchors: Vec<(usize, usize)>,
    /// For every anchor: the segment is not the same in both outlines but
    /// a line with its end points moved along itself.
    moved_line: Vec<bool>,
    /// `runs[j]` follows `anchors[j]`. Without anchors, `runs[0]` is the
    /// whole contour.
    runs: Vec<Option<Run>>,
    /// Number of units of rejection.
    units: usize,
}

impl Diff {
    /// `None` when the two outlines have the same segments.
    fn new(
        before: &Shape,
        after: &Shape,
        acceptance: Acceptance,
    ) -> Option<Self> {
        let diff = Self::align(before, after, acceptance);
        (diff.runs.iter().any(Option::is_some)
            || diff.moved_line.contains(&true))
        .then_some(diff)
    }

    /// The alignment of the two outlines, also when they have the same
    /// segments.
    fn align(before: &Shape, after: &Shape, acceptance: Acceptance) -> Self {
        let (na, nb) = (after.segs.len(), before.segs.len());
        // A segment after the pass is an anchor when exactly one segment
        // before the pass is the same, and no other segment claims it.
        let mut claim: Vec<Option<usize>> = (0..na)
            .map(|k| {
                let mut found = (0..nb).filter(|&i| after.same(k, before, i));
                match (found.next(), found.next()) {
                    (Some(i), None) => Some(i),
                    _ => None,
                }
            })
            .collect();
        let mut claims = vec![0usize; nb];
        for i in claim.iter().flatten() {
            claims[*i] += 1;
        }
        for c in &mut claim {
            if c.is_some_and(|i| claims[i] > 1) {
                *c = None;
            }
        }
        // A line that only moved its end points along itself is an
        // anchor too, under the same rule.
        let mut moved: Vec<Option<usize>> = (0..na)
            .map(|k| {
                if claim[k].is_some() {
                    return None;
                }
                let mut found = (0..nb).filter(|&i| {
                    claims[i] == 0 && after.same_line(k, before, i)
                });
                match (found.next(), found.next()) {
                    (Some(i), None) => Some(i),
                    _ => None,
                }
            })
            .collect();
        let mut moved_claims = vec![0usize; nb];
        for i in moved.iter().flatten() {
            moved_claims[*i] += 1;
        }
        for c in &mut moved {
            if c.is_some_and(|i| moved_claims[i] > 1) {
                *c = None;
            }
        }
        let mut anchors: Vec<(usize, usize)> = (0..na)
            .filter_map(|k| claim[k].or(moved[k]).map(|i| (k, i)))
            .collect();
        // Both outlines must visit the anchors in the same cyclic order.
        let m = anchors.len();
        let descents = (0..m)
            .filter(|&j| anchors[(j + 1) % m].1 <= anchors[j].1)
            .count();
        if m >= 2 && descents > 1 {
            anchors.clear();
        }
        let m = anchors.len();
        let mut diff = Self {
            moved_line: anchors
                .iter()
                .map(|&(k, _)| moved[k].is_some())
                .collect(),
            anchors,
            runs: Vec::new(),
            units: 0,
        };
        if m == 0 {
            let run = diff.run(before, after, acceptance, 0, na, 0, nb, true);
            diff.runs.push(Some(run));
            return diff;
        }
        for j in 0..m {
            let (k, i) = diff.anchors[j];
            let (k2, i2) = diff.anchors[(j + 1) % m];
            let la = (k2 + na - k - 1) % na;
            let lb = (i2 + nb - i - 1) % nb;
            let run = (la > 0 || lb > 0).then(|| {
                diff.run(
                    before,
                    after,
                    acceptance,
                    (k + 1) % na,
                    la,
                    (i + 1) % nb,
                    lb,
                    false,
                )
            });
            diff.runs.push(run);
        }
        diff
    }

    /// Divide one run into units.
    #[allow(clippy::too_many_arguments)] // the two outlines and both ranges
    fn run(
        &mut self,
        before: &Shape,
        after: &Shape,
        acceptance: Acceptance,
        a0: usize,
        la: usize,
        b0: usize,
        lb: usize,
        cyclic: bool,
    ) -> Run {
        let (na, nb) = (after.segs.len(), before.segs.len());
        let seg_a = |t: usize| &after.segs[(a0 + t) % na];
        let seg_b = |t: usize| &before.segs[(b0 + t) % nb];
        let line_a = |t: usize| after.is_line[(a0 + t) % na];
        let line_b = |t: usize| before.is_line[(b0 + t) % nb];
        // The segments correspond one to one when the counts are equal
        // and every joint stays nearer to its own old position than to
        // the old positions of the joints next to it.
        let aligned = la == lb
            && la > 0
            && (0..la).all(|t| {
                if t == 0 && !cyclic {
                    return true;
                }
                let prev = (t + la - 1) % la;
                let p = seg_a(t)[0];
                let own = (p - seg_b(t)[0]).hypot();
                own <= (p - seg_b(prev)[0]).hypot()
                    && own <= (p - seg_b(t)[3]).hypot()
            });
        let units = if !aligned {
            self.units += 1;
            RunUnits::Whole(self.units - 1)
        } else if acceptance == Acceptance::PerSegment {
            let mut labels: Vec<usize> = (0..la).collect();
            for t in 0..la {
                let next = t + 1;
                if (next < la || cyclic) && seg_a(t)[3] != seg_b(t)[3] {
                    union(&mut labels, t, next % la);
                }
            }
            RunUnits::Segments(self.number(&labels, &vec![true; la]))
        } else {
            let nodes = if cyclic { la } else { la + 1 };
            let mut labels: Vec<usize> = (0..nodes).collect();
            let mut changed = vec![false; nodes];
            for t in 0..la {
                let (s, e) = (t, (t + 1) % nodes);
                let (a, b) = (seg_a(t), seg_b(t));
                changed[s] |= a[0] != b[0];
                changed[e] |= a[3] != b[3];
                if line_a(t) != line_b(t) {
                    changed[s] = true;
                    changed[e] = true;
                    union(&mut labels, s, e);
                } else if !line_a(t) {
                    changed[s] |= a[1] != b[1];
                    changed[e] |= a[2] != b[2];
                }
            }
            // A label is changed when one of its members is.
            for t in 0..nodes {
                if changed[t] {
                    for u in 0..nodes {
                        changed[u] |= labels[u] == labels[t];
                    }
                }
            }
            let ids = self.number(&labels, &changed);
            RunUnits::Joints {
                nodes: (0..nodes).map(|t| changed[t].then(|| ids[t])).collect(),
                cyclic,
            }
        };
        Run {
            a0,
            la,
            b0,
            lb,
            units,
        }
    }

    /// Give every label with `used` members a new unit number; returns
    /// the unit of every member (meaningless for unused members).
    fn number(&mut self, labels: &[usize], used: &[bool]) -> Vec<usize> {
        let mut unit_of_label: Vec<Option<usize>> = vec![None; labels.len()];
        labels
            .iter()
            .zip(used)
            .map(|(&l, &u)| {
                if !u {
                    return 0;
                }
                *unit_of_label[l].get_or_insert_with(|| {
                    self.units += 1;
                    self.units - 1
                })
            })
            .collect()
    }

    /// The outline with the units in `reverted` taken from `before` and
    /// all other units from `after`.
    fn build(
        &self,
        before: &Shape,
        after: &Shape,
        reverted: &[bool],
    ) -> Hybrid {
        let (na, nb) = (after.segs.len(), before.segs.len());
        let mut out = Hybrid {
            shape: Shape {
                segs: Vec::with_capacity(na.max(nb)),
                is_line: Vec::with_capacity(na.max(nb)),
                implicit_close: after.implicit_close,
            },
            deps: Vec::new(),
            kinds: Vec::new(),
            check: Vec::new(),
        };
        // Position in `out` of the segment that starts the outline after
        // the pass.
        let mut start = 0usize;
        let m = self.anchors.len();
        for j in 0..m.max(1) {
            if m > 0 {
                let (k, i) = self.anchors[j];
                if k == 0 {
                    start = out.shape.segs.len();
                }
                let live = |u: Option<usize>| u.is_some_and(|u| reverted[u]);
                let prev =
                    self.runs[(j + m - 1) % m].as_ref().and_then(Run::end_unit);
                let next = self.runs[j].as_ref().and_then(Run::start_unit);
                let kind = if live(prev) { (true, i) } else { (false, k) };
                if !self.moved_line[j] {
                    out.push(
                        after.segs[k],
                        after.is_line[k],
                        [None, None],
                        kind,
                        false,
                    );
                } else {
                    // Each end of the line goes with the run on its side.
                    let (a, b) = (after.segs[k], before.segs[i]);
                    let seg = match (live(prev), live(next)) {
                        (false, false) => a,
                        (true, true) => b,
                        (true, false) => line_seg(b[0], a[3]),
                        (false, true) => line_seg(a[0], b[3]),
                    };
                    let check = !(live(prev) && live(next));
                    out.push(seg, true, [prev, next], kind, check);
                }
            }
            let Some(run) = &self.runs[j] else { continue };
            let holds_start = run.la > 0 && (na - run.a0) % na < run.la;
            let offset = (na - run.a0) % na;
            let ka = |t: usize| (run.a0 + t) % na;
            let kb = |t: usize| (run.b0 + t) % nb;
            match &run.units {
                RunUnits::Whole(u) => {
                    if reverted[*u] {
                        if holds_start {
                            start = out.shape.segs.len();
                        }
                        for t in 0..run.lb {
                            out.push(
                                before.segs[kb(t)],
                                before.is_line[kb(t)],
                                [Some(*u), Some(*u)],
                                (true, kb(t)),
                                false,
                            );
                        }
                    } else {
                        if holds_start {
                            start = out.shape.segs.len() + offset;
                        }
                        for t in 0..run.la {
                            out.push(
                                after.segs[ka(t)],
                                after.is_line[ka(t)],
                                [Some(*u), Some(*u)],
                                (false, ka(t)),
                                true,
                            );
                        }
                    }
                }
                RunUnits::Segments(units) => {
                    if holds_start {
                        start = out.shape.segs.len() + offset;
                    }
                    for (t, &u) in units.iter().enumerate() {
                        let dep = [Some(u), Some(u)];
                        if reverted[u] {
                            out.push(
                                before.segs[kb(t)],
                                before.is_line[kb(t)],
                                dep,
                                (true, kb(t)),
                                false,
                            );
                        } else {
                            out.push(
                                after.segs[ka(t)],
                                after.is_line[ka(t)],
                                dep,
                                (false, ka(t)),
                                true,
                            );
                        }
                    }
                }
                RunUnits::Joints { nodes, .. } => {
                    if holds_start {
                        start = out.shape.segs.len() + offset;
                    }
                    let is_reverted =
                        |node: usize| nodes[node].is_some_and(|u| reverted[u]);
                    for t in 0..run.la {
                        let (s, e) = (t, (t + 1) % nodes.len());
                        let dep = [nodes[s], nodes[e]];
                        let (a, b) = (after.segs[ka(t)], before.segs[kb(t)]);
                        match (is_reverted(s), is_reverted(e)) {
                            (false, false) => out.push(
                                a,
                                after.is_line[ka(t)],
                                dep,
                                (false, ka(t)),
                                true,
                            ),
                            (true, true) => out.push(
                                b,
                                before.is_line[kb(t)],
                                dep,
                                (true, kb(t)),
                                false,
                            ),
                            (rs, _) => {
                                // The two ends are different units, so the
                                // segment kind is the same before and after.
                                let line = after.is_line[ka(t)];
                                let (p0, p1) = if rs {
                                    (b[0], b[1])
                                } else {
                                    (a[0], a[1])
                                };
                                let (p2, p3) = if rs {
                                    (a[2], a[3])
                                } else {
                                    (b[2], b[3])
                                };
                                let seg = if line {
                                    line_seg(p0, p3)
                                } else {
                                    [p0, p1, p2, p3]
                                };
                                let kind = if rs {
                                    (true, kb(t))
                                } else {
                                    (false, ka(t))
                                };
                                out.push(seg, line, dep, kind, true);
                            }
                        }
                    }
                }
            }
        }
        let n = out.shape.segs.len();
        if n > 0 {
            let start = start % n;
            out.shape.segs.rotate_left(start);
            out.shape.is_line.rotate_left(start);
            out.deps.rotate_left(start);
            out.kinds.rotate_left(start);
            out.check.rotate_left(start);
        }
        out
    }
}

impl Run {
    /// The unit that the joint at the start of the run belongs to.
    fn start_unit(&self) -> Option<usize> {
        match &self.units {
            RunUnits::Whole(u) => Some(*u),
            RunUnits::Segments(units) => units.first().copied(),
            RunUnits::Joints { nodes, .. } => nodes[0],
        }
    }

    /// The unit that the joint at the end of the run belongs to.
    fn end_unit(&self) -> Option<usize> {
        match &self.units {
            RunUnits::Whole(u) => Some(*u),
            RunUnits::Segments(units) => units.last().copied(),
            RunUnits::Joints { nodes, cyclic } => {
                nodes[if *cyclic { 0 } else { nodes.len() - 1 }]
            }
        }
    }
}

/// The best one-to-one correspondence of the joints of two outlines with
/// the same segment count and no common segment: a cyclic shift, in the
/// same or the opposite direction, with the least sum of joint
/// distances. Returns (joint after, joint before) pairs.
fn cyclic_pairs(before: &Shape, after: &Shape) -> Vec<(usize, usize)> {
    let n = after.segs.len();
    let mut best: Option<(f64, usize, bool)> = None;
    for reversed in [false, true] {
        for offset in 0..n {
            let cost: f64 = (0..n)
                .map(|k| {
                    let i = if reversed {
                        (offset + n - k) % n
                    } else {
                        (offset + k) % n
                    };
                    (after.segs[k][0] - before.segs[i][0]).hypot()
                })
                .sum();
            if best.is_none_or(|(c, _, _)| cost < c) {
                best = Some((cost, offset, reversed));
            }
        }
    }
    let Some((_, offset, reversed)) = best else {
        return Vec::new();
    };
    (0..n)
        .map(|k| {
            let i = if reversed {
                (offset + n - k) % n
            } else {
                (offset + k) % n
            };
            (k, i)
        })
        .collect()
}

/// Carry the node records of `before` to `after` (see `super::nodes`).
/// `after_kinds` holds the joint kinds that the pass gave `after` (fit
/// and refine passes); without it, a kept node keeps its joint kind and
/// a new node is [`NodeKind::Unclassified`]. `px_per_unit` converts
/// distances to source pixels.
fn reconcile_tags(
    tags: ContourTags,
    next_serial: &mut u32,
    pass: &'static str,
    before: &Shape,
    after: Shape,
    after_kinds: Option<&[NodeKind]>,
    px_per_unit: f64,
) -> (ContourTags, PassEdits) {
    let before_node = tags.node;
    let before_kinds = tags.joint_kind;
    let (na, nb) = (after.segs.len(), before.segs.len());
    let mut edits = PassEdits {
        pass,
        ..PassEdits::default()
    };
    // Candidate pairs (joint after, joint before) from the alignment.
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    if na > 0 && nb > 0 {
        let diff = Diff::align(before, &after, Acceptance::PerSegment);
        if diff.anchors.is_empty() {
            if na == nb {
                pairs = cyclic_pairs(before, &after);
            }
        } else {
            for (j, &(k, i)) in diff.anchors.iter().enumerate() {
                pairs.push((k, i));
                pairs.push(((k + 1) % na, (i + 1) % nb));
                if let Some(run) = &diff.runs[j]
                    && run.la == run.lb
                {
                    for t in 1..run.la {
                        pairs.push(((run.a0 + t) % na, (run.b0 + t) % nb));
                    }
                }
            }
        }
    }
    // One to one: nearest pairs first. Two candidates for one joint come
    // from a run that lost or gained all its segments.
    let dist =
        |(k, i): (usize, usize)| (after.segs[k][0] - before.segs[i][0]).hypot();
    pairs.sort_by(|&a, &b| dist(a).total_cmp(&dist(b)).then(a.cmp(&b)));
    pairs.dedup();
    let mut from: Vec<Option<usize>> = vec![None; na];
    let mut taken = vec![false; nb];
    for &(k, i) in &pairs {
        if from[k].is_none() && !taken[i] {
            from[k] = Some(i);
            taken[i] = true;
        }
    }
    let mut node = Vec::with_capacity(na);
    let mut joint_kind = Vec::with_capacity(na);
    for k in 0..na {
        let kind_after = after_kinds.map(|kinds| kinds[k]);
        match from[k] {
            Some(i) => {
                let mut n = before_node[i];
                let d = dist((k, i));
                if d > 0.0 {
                    n.origin = Origin::Moved { by: pass };
                    edits.moved.push((n.kind, d * px_per_unit));
                }
                if let Some(kind) = kind_after
                    && kind != before_kinds[i]
                {
                    edits.retyped.push((before_kinds[i], kind));
                }
                node.push(n);
                joint_kind.push(kind_after.unwrap_or(before_kinds[i]));
            }
            None => {
                let kind = kind_after.unwrap_or(NodeKind::Unclassified);
                node.push(Node::inserted(*next_serial, kind, pass));
                *next_serial += 1;
                edits.inserted.push(kind);
                joint_kind.push(kind);
            }
        }
    }
    for i in 0..nb {
        if !taken[i] {
            edits.removed.push(before_node[i].kind);
        }
    }
    // A span whose two end joints are kept, in either direction, is the
    // same span; the other spans are replaced.
    let mut kept_before = vec![false; nb];
    for k in 0..na {
        let (Some(i), Some(i_next)) = (from[k], from[(k + 1) % na]) else {
            edits.spans_added[usize::from(after.is_line[k])] += 1;
            continue;
        };
        let span = if i_next == (i + 1) % nb {
            i
        } else if i == (i_next + 1) % nb {
            i_next
        } else {
            edits.spans_added[usize::from(after.is_line[k])] += 1;
            continue;
        };
        kept_before[span] = true;
        let kinds = (node[k].kind, node[(k + 1) % na].kind);
        match (before.is_line[span], after.is_line[k]) {
            (true, false) => edits.line_to_curve.push(kinds),
            (false, true) => edits.curve_to_line.push(kinds),
            _ => {}
        }
    }
    for (i, kept) in kept_before.iter().enumerate() {
        if !kept {
            edits.spans_removed[usize::from(before.is_line[i])] += 1;
        }
    }
    (
        ContourTags {
            node,
            joint_kind,
            is_line: after.is_line,
        },
        edits,
    )
}

/// An outline made of parts of the outlines before and after a pass.
struct Hybrid {
    shape: Shape,
    /// The units that the first and second half of each segment depend
    /// on; `None` for a half that the pass did not change.
    deps: Vec<[Option<usize>; 2]>,
    /// Where the joint kind at the start of each segment comes from:
    /// (true, i) for joint `i` before the pass, (false, k) for joint `k`
    /// after it.
    kinds: Vec<(bool, usize)>,
    /// The segment is new in this outline and must be measured.
    check: Vec<bool>,
}

impl Hybrid {
    fn push(
        &mut self,
        seg: [Point; 4],
        is_line: bool,
        deps: [Option<usize>; 2],
        kind: (bool, usize),
        check: bool,
    ) {
        self.shape.segs.push(seg);
        self.shape.is_line.push(is_line);
        self.deps.push(deps);
        self.kinds.push(kind);
        self.check.push(check);
    }
}

/// An outline as line pieces in pixel space, indexed for distance
/// queries, with the segment of every piece.
struct Candidate {
    grid: SegmentGrid,
    piece_seg: Vec<u32>,
    /// Piece index range of every segment.
    seg_range: Vec<(usize, usize)>,
}

impl Candidate {
    /// `px_per_unit` converts the coordinates of `shape` to pixels.
    fn new(shape: &Shape, px_per_unit: f64) -> Self {
        let px = |p: Point| Point::new(p.x * px_per_unit, p.y * px_per_unit);
        let mut pieces = Vec::new();
        let mut piece_seg = Vec::new();
        let mut seg_range = Vec::with_capacity(shape.segs.len());
        for (j, seg) in shape.segs.iter().enumerate() {
            let lo = pieces.len();
            if shape.is_line[j] {
                pieces.extend(oracle::densify(&[[px(seg[0]), px(seg[3])]]));
            } else {
                oracle::cubic_pieces(
                    &[px(seg[0]), px(seg[1]), px(seg[2]), px(seg[3])],
                    &mut pieces,
                );
            }
            piece_seg.resize(pieces.len(), j as u32);
            seg_range.push((lo, pieces.len()));
        }
        Self {
            grid: SegmentGrid::new(pieces),
            piece_seg,
            seg_range,
        }
    }

    /// 1 when piece `pi` is in the second half of its segment, else 0.
    fn half(&self, pi: usize) -> usize {
        let (lo, hi) = self.seg_range[self.piece_seg[pi] as usize];
        usize::from(pi >= lo + (hi - lo) / 2)
    }
}

/// What a pass proposed and what the guard reverted, for one contour.
struct PassStat {
    pass: &'static str,
    units: usize,
    reverted: usize,
}

/// The result of judging one proposal.
enum Verdict {
    /// Accept the proposal as given.
    Proposal,
    /// Keep the outline before the pass.
    Before,
    /// Accept a part of the proposal.
    Mixed(Hybrid),
}

/// The source guard of one contour (see the module docs).
struct Guard {
    source: SourceOracle,
    /// Length (px) of every source ring piece.
    piece_len: Vec<f64>,
    /// The section fit tolerance (px): the lowest budget.
    floor: f64,
    /// Edge softness of the source raster (px); see the module docs.
    edge_sigma: f64,
    /// Budget (px) of every source ring piece.
    limit: Vec<f64>,
    /// The budget has not yet taken the deviation of the current outline
    /// (at entry, and after a required pass).
    stale: bool,
    stats: Vec<PassStat>,
}

impl Guard {
    fn new(source: &[(f64, f64)], fit_tolerance: f64) -> Self {
        let source = SourceOracle::new(source);
        let piece_len: Vec<f64> = source
            .grid
            .pieces
            .iter()
            .map(|&[a, b]| (b - a).hypot())
            .collect();
        Self {
            limit: vec![fit_tolerance; piece_len.len()],
            piece_len,
            source,
            floor: fit_tolerance,
            edge_sigma: 0.0,
            stale: true,
            stats: Vec::new(),
        }
    }

    /// Raise the budget to the deviation of `shape` wherever that is
    /// larger. A deviation of size `d` at one source piece raises the
    /// budget of the pieces within arc length `d` of it.
    fn absorb(&mut self, shape: &Shape, px_per_unit: f64) {
        let candidate = Candidate::new(shape, px_per_unit);
        let n = self.limit.len();
        let mut deviation = vec![0.0f64; n];
        for &[p, _] in &candidate.grid.pieces {
            let (d, i) = self.source.grid.nearest_indexed(p);
            deviation[i] = deviation[i].max(d);
        }
        for (&[s, _], &i) in
            self.source.samples.iter().zip(&self.source.sample_piece)
        {
            let d = candidate.grid.nearest(s);
            deviation[i as usize] = deviation[i as usize].max(d);
        }
        for (i, &d) in deviation.iter().enumerate() {
            if d <= self.floor || !d.is_finite() {
                continue;
            }
            self.limit[i] = self.limit[i].max(d);
            let mut reach = 0.0;
            for step in 1..n {
                let j = (i + step) % n;
                reach += self.piece_len[j];
                if reach > d {
                    break;
                }
                self.limit[j] = self.limit[j].max(d);
            }
            let mut reach = 0.0;
            for step in 1..n {
                let j = (i + n - step) % n;
                reach += self.piece_len[j];
                if reach > d {
                    break;
                }
                self.limit[j] = self.limit[j].max(d);
            }
        }
    }

    /// The budget of every source piece with the corner allowance of
    /// `shape` (see the module docs).
    fn limits(&self, shape: &Shape, px_per_unit: f64) -> Vec<f64> {
        let mut limit = self.limit.clone();
        if self.edge_sigma <= 0.0 {
            return limit;
        }
        let n = shape.segs.len();
        // Direction of a segment at one end, from its control polygon.
        let direction = |seg: &[Point; 4], at_start: bool| {
            (1..4)
                .map(|k| {
                    if at_start {
                        seg[k] - seg[0]
                    } else {
                        seg[3] - seg[3 - k]
                    }
                })
                .find(|d| d.hypot() > COMPARE_EPS)
        };
        let kernel = GAUSSIAN_SUPPORT_SIGMAS * self.edge_sigma;
        for j in 0..n {
            let (Some(arriving), Some(leaving)) = (
                direction(&shape.segs[(j + n - 1) % n], false),
                direction(&shape.segs[j], true),
            ) else {
                continue;
            };
            let turn = arriving.cross(leaving).atan2(arriving.dot(leaving));
            let retreat = corner_retreat(self.edge_sigma, turn);
            let budget = self.floor + retreat;
            let joint = shape.segs[j][0];
            let joint =
                Point::new(joint.x * px_per_unit, joint.y * px_per_unit);
            // The raster moves the boundary within the kernel support of
            // the corner, and those pieces are up to `retreat` from it.
            let reach = kernel + retreat;
            for (i, piece) in self.source.grid.pieces.iter().enumerate() {
                if limit[i] < budget && (piece[0] - joint).hypot() <= reach {
                    limit[i] = budget;
                }
            }
        }
        limit
    }

    /// The source samples whose distance to the outline can grow when the
    /// changed segments of `before` are replaced: the samples within
    /// their budget of the bounding box of one of those segments.
    fn affected(
        &self,
        before: &Shape,
        diff: &Diff,
        px_per_unit: f64,
    ) -> Vec<u32> {
        let samples = self.source.samples.len() as u32;
        if diff.anchors.is_empty() {
            return (0..samples).collect();
        }
        let nb = before.segs.len();
        let corner_reach = GAUSSIAN_SUPPORT_SIGMAS * self.edge_sigma;
        let mut boxes: Vec<[f64; 4]> = Vec::new();
        let runs = diff
            .runs
            .iter()
            .flatten()
            .flat_map(|run| (0..run.lb).map(|t| (run.b0 + t) % nb));
        let lines = diff
            .anchors
            .iter()
            .zip(&diff.moved_line)
            .filter_map(|(&(_, i), &moved)| moved.then_some(i));
        for index in [runs.collect::<Vec<_>>(), lines.collect()] {
            for i in index {
                let seg = &before.segs[i];
                let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
                for p in seg {
                    b[0] = b[0].min(p.x * px_per_unit);
                    b[1] = b[1].min(p.y * px_per_unit);
                    b[2] = b[2].max(p.x * px_per_unit);
                    b[3] = b[3].max(p.y * px_per_unit);
                }
                boxes.push(b);
            }
        }
        (0..samples)
            .filter(|&si| {
                let s = self.source.samples[si as usize][0];
                // A corner allowance is at most the kernel support.
                let reach = self.limit
                    [self.source.sample_piece[si as usize] as usize]
                    .max(self.floor + corner_reach)
                    + COMPARE_EPS;
                boxes.iter().any(|b| {
                    let dx = (b[0] - s.x).max(s.x - b[2]).max(0.0);
                    let dy = (b[1] - s.y).max(s.y - b[3]).max(0.0);
                    dx * dx + dy * dy <= reach * reach
                })
            })
            .collect()
    }

    /// For every segment of `hybrid`, whether the outline leaves the
    /// budget at its first and at its second half.
    fn violations(
        &self,
        hybrid: &Hybrid,
        affected: &[u32],
        px_per_unit: f64,
    ) -> Vec<[bool; 2]> {
        let candidate = Candidate::new(&hybrid.shape, px_per_unit);
        let limits = self.limits(&hybrid.shape, px_per_unit);
        let mut out = vec![[false; 2]; hybrid.shape.segs.len()];
        // Outline to source: only new segments can leave the budget.
        for (j, &(lo, hi)) in candidate.seg_range.iter().enumerate() {
            if !hybrid.check[j] {
                continue;
            }
            for pi in lo..hi {
                let (d, i) = self
                    .source
                    .grid
                    .nearest_indexed(candidate.grid.pieces[pi][0]);
                if d > limits[i] + COMPARE_EPS {
                    out[j][candidate.half(pi)] = true;
                }
            }
        }
        // Source to outline.
        for &si in affected {
            let s = self.source.samples[si as usize][0];
            let limit = limits[self.source.sample_piece[si as usize] as usize];
            let (d, pi) = candidate.grid.nearest_indexed(s);
            if d > limit + COMPARE_EPS {
                out[candidate.piece_seg[pi] as usize][candidate.half(pi)] =
                    true;
            }
        }
        out
    }

    /// Decide how much of the proposal `after` replaces `before`.
    fn judge(
        &mut self,
        pass: &'static str,
        acceptance: Acceptance,
        before: &Shape,
        after: &Shape,
        px_per_unit: f64,
    ) -> Verdict {
        if before.segs.is_empty() || after.segs.is_empty() {
            return Verdict::Proposal;
        }
        if acceptance == Acceptance::Required {
            self.stale |= before != after;
            return Verdict::Proposal;
        }
        let Some(diff) = Diff::new(before, after, acceptance) else {
            return Verdict::Proposal;
        };
        if self.stale {
            self.absorb(before, px_per_unit);
            self.stale = false;
        }
        let affected = self.affected(before, &diff, px_per_unit);
        let mut reverted = vec![false; diff.units];
        let verdict = loop {
            let hybrid = diff.build(before, after, &reverted);
            let violations = self.violations(&hybrid, &affected, px_per_unit);
            let n = violations.len();
            let live = |u: Option<usize>| u.filter(|&u| !reverted[u]);
            let mut revert: Vec<usize> = Vec::new();
            let mut any = false;
            for (j, v) in violations.iter().enumerate() {
                let [first, second] = hybrid.deps[j];
                let mut found = !(v[0] || v[1]);
                any |= v[0] || v[1];
                if v[0]
                    && let Some(u) = live(first).or(live(second))
                {
                    revert.push(u);
                    found = true;
                }
                if v[1]
                    && let Some(u) = live(second).or(live(first))
                {
                    revert.push(u);
                    found = true;
                }
                if found {
                    continue;
                }
                // The segment has nothing left to revert: revert the
                // nearest units on both sides of it.
                for step in 1..n {
                    let near = [(j + step) % n, (j + n - step) % n];
                    let units: Vec<usize> = near
                        .iter()
                        .flat_map(|&q| hybrid.deps[q])
                        .filter_map(live)
                        .collect();
                    if !units.is_empty() {
                        revert.extend(units);
                        break;
                    }
                }
            }
            if !any {
                break if reverted.contains(&true) {
                    Verdict::Mixed(hybrid)
                } else {
                    Verdict::Proposal
                };
            }
            for u in revert {
                reverted[u] = true;
            }
            if reverted.iter().all(|&r| r) {
                break Verdict::Before;
            }
        };
        self.stats.push(PassStat {
            pass,
            units: diff.units,
            reverted: reverted.iter().filter(|&&r| r).count(),
        });
        verdict
    }
}

/// Runs the post-fit passes of one contour.
pub(crate) struct PassDriver {
    /// Raster-confirmed corrections to apply after curve simplification.
    pub(super) pending_caps: Vec<super::fit::caps::Cap>,
    /// Source deviation after every pass; present when recording.
    ledger: Option<ContourLedger>,
    /// Absent when the contour has no source boundary or the guard is
    /// disabled: every proposal is then accepted.
    guard: Option<Guard>,
    /// Font units per source pixel.
    units_per_px: f64,
    /// Node and span tags from section fitting through font-unit cleanup.
    /// Absent before entry or when a path loses its correspondence.
    tags: Option<ContourTags>,
    /// The serial number of the next new node.
    next_serial: u32,
    /// The structure edits of every pass.
    structure: StructureLedger,
    /// Record the structure edits (see `super::nodes`).
    record_structure: bool,
}

impl PassDriver {
    /// A driver for the contour whose raw iso-contour is `source` (pixel
    /// space). `units_per_px` is the font-unit size of one source pixel,
    /// `fit_tolerance` the section fit tolerance in pixels. With
    /// `record`, the driver keeps a deviation ledger.
    pub(crate) fn new(
        source: &[(f64, f64)],
        units_per_px: f64,
        fit_tolerance: f64,
        record: bool,
    ) -> Self {
        Self {
            pending_caps: Vec::new(),
            ledger: record.then(|| ContourLedger::new(source, units_per_px)),
            guard: (guard_enabled() && source.len() >= 3)
                .then(|| Guard::new(source, fit_tolerance)),
            units_per_px,
            tags: None,
            next_serial: 0,
            structure: StructureLedger::default(),
            record_structure: nodes::enabled(),
        }
    }

    /// Set the edge softness of the source raster (px), which gives the
    /// corner joints of an outline their allowance (see the module docs).
    pub(crate) fn with_edge_softness(mut self, edge_sigma: f64) -> Self {
        if let Some(guard) = self.guard.as_mut() {
            guard.edge_sigma = edge_sigma.max(0.0);
        }
        self
    }

    /// A driver without a source boundary: passes run as given.
    #[cfg(test)]
    pub(crate) fn unsourced() -> Self {
        Self {
            pending_caps: Vec::new(),
            ledger: None,
            guard: None,
            units_per_px: 1.0,
            tags: None,
            next_serial: 0,
            structure: StructureLedger::default(),
            record_structure: nodes::enabled(),
        }
    }

    /// Record the fit target (see [`ContourLedger::record_target`]).
    pub(super) fn target(&mut self, smoothed: &[(f64, f64)], splits: &[Split]) {
        if let Some(l) = self.ledger.as_mut() {
            l.record_target(smoothed, splits);
        }
    }

    /// Take `contour` as the state that enters the post-fit passes.
    /// `stage` names the step that produced it.
    pub(super) fn enter(
        &mut self,
        stage: &'static str,
        contour: &FittedContour,
        node: Vec<Node>,
    ) {
        if let Some(l) = self.ledger.as_mut() {
            l.record_fitted(stage, contour);
        }
        self.structure.entry = node.iter().map(|n| n.kind).collect();
        self.next_serial = node.iter().map(|n| n.id.0 + 1).max().unwrap_or(0);
        self.tags = Some(ContourTags {
            joint_kind: contour
                .joint_kind
                .iter()
                .copied()
                .map(Into::into)
                .collect(),
            is_line: contour.is_line.clone(),
            node,
        });
    }

    /// [`Self::enter`] for a contour that skips the fit passes and is
    /// already a pixel-space path. Its nodes are unplanned.
    pub(super) fn enter_path(&mut self, stage: &'static str, path: &BezPath) {
        if let Some(l) = self.ledger.as_mut() {
            l.record_path(stage, path, false);
        }
        self.tags =
            Shape::from_path(path).map(|s| ContourTags::unplanned(s.is_line));
        let n = self.tags.as_ref().map_or(0, |t| t.node.len());
        self.structure.entry = vec![NodeKind::Unplanned; n];
        self.next_serial = n as u32;
    }

    /// Record the edits of one pass when the ledger is reported.
    fn record_edits(&mut self, edits: PassEdits) {
        if self.record_structure && !edits.is_empty() {
            self.structure.passes.push(edits);
        }
    }

    /// Run one pass on the pixel-space contour.
    pub(super) fn fitted(
        &mut self,
        pass: &'static str,
        acceptance: Acceptance,
        contour: FittedContour,
        run: impl FnOnce(FittedContour) -> FittedContour,
    ) -> FittedContour {
        let before = contour.clone();
        let result = match self.guard.as_mut() {
            None => run(contour),
            Some(guard) => {
                let proposal = run(contour);
                let verdict = guard.judge(
                    pass,
                    acceptance,
                    &Shape::from_fitted(&before),
                    &Shape::from_fitted(&proposal),
                    1.0,
                );
                match verdict {
                    Verdict::Proposal => proposal,
                    Verdict::Before => before.clone(),
                    Verdict::Mixed(hybrid) => FittedContour {
                        joint_kind: hybrid
                            .kinds
                            .iter()
                            .map(|&(from_before, i)| {
                                if from_before {
                                    before.joint_kind[i]
                                } else {
                                    proposal.joint_kind[i]
                                }
                            })
                            .collect(),
                        segs: hybrid.shape.segs,
                        is_line: hybrid.shape.is_line,
                    },
                }
            }
        };
        if self.tags.is_some() && before != result {
            let kinds = result
                .joint_kind
                .iter()
                .copied()
                .map(Into::into)
                .collect::<Vec<_>>();
            self.carry(
                pass,
                &Shape::from_fitted(&before),
                Shape::from_fitted(&result),
                Some(&kinds),
                1.0,
            );
        }
        if let Some(l) = self.ledger.as_mut() {
            l.record_fitted(pass, &result);
        }
        result
    }

    /// Judge the font-unit path `after` that a pass proposed in place of
    /// `before`, and replace it with the accepted outline.
    fn path(
        &mut self,
        pass: &'static str,
        acceptance: Acceptance,
        before: &BezPath,
        after: &mut BezPath,
    ) {
        if let Some(guard) = self.guard.as_mut()
            && before != &*after
            && let (Some(b), Some(a)) =
                (Shape::from_path(before), Shape::from_path(after))
        {
            let px_per_unit = 1.0 / self.units_per_px;
            match guard.judge(pass, acceptance, &b, &a, px_per_unit) {
                Verdict::Proposal => {}
                Verdict::Before => *after = before.clone(),
                Verdict::Mixed(hybrid) => *after = hybrid.shape.to_path(),
            }
        }
        if let Some(l) = self.ledger.as_mut() {
            l.record_path(pass, after, true);
        }
        self.carry_path(pass, before, after);
    }

    /// Carry the tags of the path `before` to the accepted path `after`.
    fn carry_path(
        &mut self,
        pass: &'static str,
        before: &BezPath,
        after: &BezPath,
    ) {
        if before == after || self.tags.is_none() {
            return;
        }
        if let (Some(b), Some(a)) =
            (Shape::from_path(before), Shape::from_path(after))
        {
            self.carry(pass, &b, a, None, 1.0 / self.units_per_px);
        } else {
            self.tags = None;
            self.record_edits(PassEdits {
                pass,
                lost: true,
                ..Default::default()
            });
        }
    }

    fn carry(
        &mut self,
        pass: &'static str,
        before: &Shape,
        after: Shape,
        kinds: Option<&[NodeKind]>,
        px_per_unit: f64,
    ) {
        if let Some(tags) = self.tags.take() {
            if tags.node.len() != before.segs.len() {
                self.record_edits(PassEdits {
                    pass,
                    lost: true,
                    ..Default::default()
                });
                return;
            }
            let (tags, edits) = reconcile_tags(
                tags,
                &mut self.next_serial,
                pass,
                before,
                after,
                kinds,
                px_per_unit,
            );
            self.tags = Some(tags);
            self.record_edits(edits);
        }
    }

    /// The tags of the path after the last pass, when node identity
    /// reached it.
    pub(crate) fn tags(&self) -> Option<&ContourTags> {
        self.tags.as_ref()
    }

    pub(crate) fn has_pending_caps(&self) -> bool {
        !self.pending_caps.is_empty()
    }

    /// Insert a confirmed cap when its two original flank identities survive.
    pub(crate) fn cap_proposal(
        &self,
        path: &BezPath,
        pass: CapPass,
    ) -> Option<BezPath> {
        if self.pending_caps.is_empty() {
            return None;
        }
        let tags = self.tags.as_ref()?;
        let mut shape = Shape::from_path(path)?;
        let n = shape.segs.len();
        if n != tags.node.len() {
            return None;
        }
        let mut changed = false;
        // Insert from the end so original node indices remain valid.
        for i in (0..n).rev() {
            let Some(cap) = self
                .pending_caps
                .iter()
                .find(|cap| cap.joint == tags.node[i].id)
            else {
                continue;
            };
            let prev = (i + shape.segs.len() - 1) % shape.segs.len();
            let neighbors =
                [tags.node[(i + n - 1) % n].id, tags.node[(i + 1) % n].id];
            let indices = if neighbors == cap.neighbors {
                [0, 1]
            } else if neighbors == [cap.neighbors[1], cap.neighbors[0]] {
                [1, 0]
            } else {
                continue;
            };
            let Some([(a, ha), (b, hb)]) = cap.correction(
                pass,
                indices,
                &shape.segs,
                &shape.is_line,
                i,
                self.units_per_px,
            ) else {
                continue;
            };
            if shape.is_line[prev] {
                shape.segs[prev] = line_seg(shape.segs[prev][0], a);
            } else {
                shape.segs[prev][2] = ha;
                shape.segs[prev][3] = a;
            }
            if shape.is_line[i] {
                shape.segs[i] = line_seg(b, shape.segs[i][3]);
            } else {
                shape.segs[i][1] = hb;
                shape.segs[i][0] = b;
            }
            shape.segs.insert(i, line_seg(a, b));
            shape.is_line.insert(i, true);
            changed = true;
        }
        changed.then(|| shape.to_path())
    }

    /// The ledger, when the driver recorded one.
    pub(crate) fn into_ledger(self) -> Option<ContourLedger> {
        self.ledger
    }
}

/// Run one cleanup pass on the font-unit paths of a glyph. `run` maps all
/// paths to the proposed paths (same count and order). `drivers` holds one
/// driver per path, or is `None` when the paths have no source boundary.
pub(crate) fn run_paths(
    drivers: Option<&mut [PassDriver]>,
    pass: &'static str,
    acceptance: Acceptance,
    paths: &[BezPath],
    run: impl FnOnce(&[BezPath]) -> Vec<BezPath>,
) -> Vec<BezPath> {
    let mut proposal = run(paths);
    if let Some(drivers) = drivers
        && drivers.len() == paths.len()
        && proposal.len() == paths.len()
    {
        for ((driver, before), after) in
            drivers.iter_mut().zip(paths).zip(&mut proposal)
        {
            driver.path(pass, acceptance, before, after);
        }
    }
    proposal
}

/// Report the structure ledgers of the contours (see `super::nodes`).
pub(crate) fn emit_structure(drivers: &[PassDriver]) {
    let ledgers: Vec<&StructureLedger> =
        drivers.iter().map(|d| &d.structure).collect();
    nodes::emit(&ledgers);
}

/// Report what the guards reverted: one line per pass and contour to
/// stderr when the oracle report is enabled, and one `source_guard` JSONL
/// record per contour when decision logging is on.
pub(crate) fn emit_guard(drivers: &[PassDriver]) {
    let report = oracle::enabled();
    let jsonl = crate::ml::mldata::enabled();
    if !report && !jsonl {
        return;
    }
    let tag = std::env::var("IMG2BEZ_LOG_TAG").unwrap_or_default();
    for (ci, driver) in drivers.iter().enumerate() {
        let Some(guard) = &driver.guard else { continue };
        let mut body = format!("\"contour\":{ci},\"passes\":[");
        for (i, s) in guard.stats.iter().enumerate() {
            if report && s.reverted > 0 {
                eprintln!(
                    "  guard {tag} contour={ci} pass={} units={} reverted={}",
                    s.pass, s.units, s.reverted
                );
            }
            if i > 0 {
                body.push(',');
            }
            body.push_str(&format!(
                "{{\"pass\":\"{}\",\"units\":{},\"reverted\":{}}}",
                s.pass, s.units, s.reverted
            ));
        }
        body.push(']');
        if jsonl {
            crate::ml::mldata::log_json("source_guard", &body);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::fit::SplitKind;
    use super::*;
    use std::f64::consts::{FRAC_PI_2, TAU};

    const CENTER: Point = Point::new(200.0, 200.0);
    const RADIUS: f64 = 100.0;
    const FIT_TOLERANCE: f64 = 2.0;

    fn circle_ring() -> Vec<(f64, f64)> {
        (0..2048)
            .map(|i| {
                let a = i as f64 / 2048.0 * TAU;
                (CENTER.x + RADIUS * a.cos(), CENTER.y + RADIUS * a.sin())
            })
            .collect()
    }

    /// Four-cubic circle approximation (kappa handles).
    fn circle_cubics() -> FittedContour {
        let k = 0.552_284_75 * RADIUS;
        let segs = (0..4)
            .map(|q| {
                let a0 = q as f64 * FRAC_PI_2;
                let a1 = a0 + FRAC_PI_2;
                let p0 = CENTER + kurbo::Vec2::new(a0.cos(), a0.sin()) * RADIUS;
                let p3 = CENTER + kurbo::Vec2::new(a1.cos(), a1.sin()) * RADIUS;
                let t0 = kurbo::Vec2::new(-a0.sin(), a0.cos());
                let t1 = kurbo::Vec2::new(-a1.sin(), a1.cos());
                [p0, p0 + t0 * k, p3 - t1 * k, p3]
            })
            .collect();
        FittedContour {
            segs,
            is_line: vec![false; 4],
            joint_kind: vec![SplitKind::ExtremumX; 4],
        }
    }

    fn driver() -> PassDriver {
        PassDriver::new(&circle_ring(), 1.0, FIT_TOLERANCE, false)
    }

    #[test]
    fn pass_that_moves_a_curve_off_the_source_is_rejected() {
        let mut driver = driver();
        let before = circle_cubics();
        let result = driver.fitted(
            "bulge",
            Acceptance::PerSegment,
            circle_cubics(),
            |mut c| {
                // A 40 px handle shift moves the curve about 15 px.
                c.segs[0][1] += kurbo::Vec2::new(40.0, 0.0);
                c
            },
        );
        assert_eq!(result.segs, before.segs);
        let stat = &driver.guard.as_ref().unwrap().stats[0];
        assert_eq!((stat.pass, stat.units, stat.reverted), ("bulge", 1, 1));
    }

    #[test]
    fn pass_within_the_fit_tolerance_is_accepted() {
        let mut driver = driver();
        let shift = kurbo::Vec2::new(2.0, 0.0);
        let result = driver.fitted(
            "nudge",
            Acceptance::PerSegment,
            circle_cubics(),
            |mut c| {
                // A 2 px handle shift moves the curve less than 1 px.
                c.segs[0][1] += shift;
                c
            },
        );
        assert_eq!(result.segs[0][1], circle_cubics().segs[0][1] + shift);
        let stat = &driver.guard.as_ref().unwrap().stats[0];
        assert_eq!((stat.units, stat.reverted), (1, 0));
    }

    #[test]
    fn only_the_edit_that_leaves_the_budget_is_reverted() {
        let mut driver = driver();
        let before = circle_cubics();
        let small = kurbo::Vec2::new(0.0, 2.0);
        let result = driver.fitted(
            "two_edits",
            Acceptance::PerSegment,
            circle_cubics(),
            |mut c| {
                c.segs[0][1] += kurbo::Vec2::new(40.0, 0.0);
                c.segs[2][1] += small;
                c
            },
        );
        assert_eq!(result.segs[0], before.segs[0], "the bad edit is reverted");
        assert_eq!(result.segs[1], before.segs[1]);
        assert_eq!(result.segs[2][1], before.segs[2][1] + small);
        assert_eq!(result.segs[3], before.segs[3]);
        let stat = &driver.guard.as_ref().unwrap().stats[0];
        assert_eq!((stat.units, stat.reverted), (2, 1));
    }

    #[test]
    fn joint_edit_is_reverted_with_both_of_its_handles() {
        let mut driver = driver();
        let before = circle_cubics();
        let result = driver.fitted(
            "rotate_joint",
            Acceptance::PerJoint,
            circle_cubics(),
            |mut c| {
                // Rotate both handles at the joint between segments 0 and
                // 1 by a large angle, and move the joint between segments
                // 2 and 3 by 1 px.
                let joint = c.segs[1][0];
                let turn = kurbo::Affine::rotate_about(0.6, joint);
                c.segs[0][2] = turn * c.segs[0][2];
                c.segs[1][1] = turn * c.segs[1][1];
                let moved = c.segs[3][0] + kurbo::Vec2::new(0.0, 1.0);
                c.segs[2][3] = moved;
                c.segs[3][0] = moved;
                c
            },
        );
        assert_eq!(result.segs[0], before.segs[0]);
        assert_eq!(result.segs[1], before.segs[1]);
        assert_ne!(result.segs[2][3], before.segs[2][3]);
        assert_eq!(result.segs[2][3], result.segs[3][0]);
    }

    /// The circle with its joints recorded as plan nodes, and a driver
    /// without a source boundary that records the structure edits.
    fn recording_driver() -> PassDriver {
        let mut driver = PassDriver::unsourced();
        driver.record_structure = true;
        let circle = circle_cubics();
        driver.enter(
            "fit_sections",
            &circle,
            nodes::selected_nodes(&circle.joint_kind),
        );
        driver
    }

    fn ids(nodes: &[Node]) -> Vec<u32> {
        nodes.iter().map(|n| n.id.0).collect()
    }

    #[test]
    fn removed_node_is_recorded() {
        let mut driver = recording_driver();
        driver.fitted(
            "merge",
            Acceptance::PerSegment,
            circle_cubics(),
            |mut c| {
                // One cubic in place of the first two quarter arcs.
                let (a, b) = (c.segs[0], c.segs[1]);
                c.segs.splice(0..2, [[a[0], a[1], b[2], b[3]]]);
                c.is_line.remove(1);
                c.joint_kind.remove(1);
                c
            },
        );
        assert_eq!(ids(&driver.tags().unwrap().node), [0, 2, 3]);
        let edits = &driver.structure.passes[0];
        assert_eq!(edits.removed, [NodeKind::ExtremumX]);
        assert!(edits.inserted.is_empty() && edits.moved.is_empty());
        assert_eq!((edits.spans_removed, edits.spans_added), ([2, 0], [1, 0]));
    }

    #[test]
    fn moved_node_keeps_its_id() {
        let mut driver = recording_driver();
        driver.fitted(
            "nudge_joint",
            Acceptance::PerJoint,
            circle_cubics(),
            |mut c| {
                let shift = kurbo::Vec2::new(0.0, 1.0);
                c.segs[0][3] += shift;
                c.segs[1][0] += shift;
                c
            },
        );
        assert_eq!(ids(&driver.tags().unwrap().node), [0, 1, 2, 3]);
        assert_eq!(
            driver.tags().unwrap().node[1].origin,
            Origin::Moved { by: "nudge_joint" }
        );
        let edits = &driver.structure.passes[0];
        assert_eq!(edits.moved.len(), 1);
        assert!((edits.moved[0].1 - 1.0).abs() < 1e-9);
        assert!(edits.inserted.is_empty() && edits.removed.is_empty());
    }

    #[test]
    fn inserted_node_gets_a_new_id_and_the_pass_name() {
        let mut driver = recording_driver();
        driver.fitted(
            "split",
            Acceptance::PerSegment,
            circle_cubics(),
            |mut c| {
                let cubic = kurbo::CubicBez::new(
                    c.segs[2][0],
                    c.segs[2][1],
                    c.segs[2][2],
                    c.segs[2][3],
                );
                let (l, r) = kurbo::ParamCurve::subdivide(&cubic);
                c.segs.splice(
                    2..3,
                    [[l.p0, l.p1, l.p2, l.p3], [r.p0, r.p1, r.p2, r.p3]],
                );
                c.is_line.insert(3, false);
                c.joint_kind.insert(3, SplitKind::FitterJoint);
                c
            },
        );
        assert_eq!(ids(&driver.tags().unwrap().node), [0, 1, 2, 4, 3]);
        assert_eq!(
            driver.tags().unwrap().node[3].origin,
            Origin::InsertedBy("split")
        );
        assert_eq!(driver.tags().unwrap().node[3].kind, NodeKind::FitterJoint);
        assert_eq!(driver.structure.passes[0].inserted.len(), 1);
    }

    #[test]
    fn unchanged_geometry_keeps_nodes_and_records_retyping_once() {
        let mut driver = recording_driver();
        let nodes = driver.tags().unwrap().node.clone();
        let contour = driver.fitted(
            "retype",
            Acceptance::PerJoint,
            circle_cubics(),
            |mut c| {
                c.joint_kind[0] = SplitKind::Corner;
                c
            },
        );
        driver.fitted("unchanged", Acceptance::PerJoint, contour, |c| c);
        let tags = driver.tags().unwrap();
        assert_eq!(tags.node, nodes);
        assert_eq!(tags.joint_kind[0], NodeKind::Corner);
        assert_eq!(driver.structure.passes.len(), 1);
        assert_eq!(
            driver.structure.passes[0].retyped,
            [(NodeKind::ExtremumX, NodeKind::Corner)]
        );
    }

    #[test]
    fn span_model_change_is_recorded() {
        let mut driver = PassDriver::unsourced();
        driver.record_structure = true;
        let square = rounded_square([20.0; 4]);
        driver.enter(
            "fit_sections",
            &square,
            nodes::selected_nodes(&square.joint_kind),
        );
        driver.fitted("bend", Acceptance::PerSegment, square, |mut c| {
            // The first line becomes a cubic with the same ends.
            let s = c.segs[0];
            c.segs[0] = [s[0], s[1] + kurbo::Vec2::new(0.0, 1.0), s[2], s[3]];
            c.is_line[0] = false;
            c
        });
        let edits = &driver.structure.passes[0];
        assert_eq!(
            edits.line_to_curve,
            [(NodeKind::Tangent, NodeKind::Tangent)]
        );
        assert!(edits.inserted.is_empty() && edits.removed.is_empty());
    }

    #[test]
    fn reversed_path_keeps_its_node_ids() {
        let driver = recording_driver();
        let path = super::super::fit::contour_to_bezpath(&circle_cubics());
        let reversed = {
            let c = circle_cubics();
            let segs: Vec<[Point; 4]> = c
                .segs
                .iter()
                .rev()
                .map(|s| [s[3], s[2], s[1], s[0]])
                .collect();
            let mut p = BezPath::new();
            p.move_to(segs[0][0]);
            for s in &segs {
                p.curve_to(s[1], s[2], s[3]);
            }
            p.push(PathEl::ClosePath);
            p
        };
        let mut drivers = [driver];
        run_paths(
            Some(&mut drivers),
            "reverse",
            Acceptance::Required,
            std::slice::from_ref(&path),
            |_| vec![reversed.clone()],
        );
        let tags = drivers[0].tags().unwrap();
        // Reversed joint k is the end of original segment 3 - k.
        assert_eq!(ids(&tags.node), [0, 3, 2, 1]);
        // No structure edit; the joints of the test circle move by the
        // rounding error of its construction at most.
        for edits in &drivers[0].structure.passes {
            assert!(edits.inserted.is_empty() && edits.removed.is_empty());
            assert!(edits.line_to_curve.is_empty());
            assert!(edits.moved.iter().all(|&(_, d)| d < 1e-9));
        }
    }

    #[test]
    fn cap_matches_node_ids_after_reversal_and_skips_a_missing_flank() {
        let mut driver = recording_driver();
        let path = super::super::fit::contour_to_bezpath(&circle_cubics());
        let ends = [
            (Point::new(300., 199.), kurbo::Vec2::new(0., -1.)),
            (Point::new(300., 201.), kurbo::Vec2::new(0., 1.)),
        ];
        driver.pending_caps.push(super::super::fit::caps::Cap {
            joint: nodes::NodeId(0),
            neighbors: [nodes::NodeId(3), nodes::NodeId(1)],
            curve_handles: Some([
                Point::new(300., 180.),
                Point::new(300., 220.),
            ]),
            raster: super::super::refine::RasterTarget::new(
                &image::GrayImage::new(1, 1),
                false,
                1.,
            ),
            ends,
        });
        let forward = driver
            .cap_proposal(&path, CapPass::Curved)
            .expect("forward cap");
        let mut reversed = path.reverse_subpaths();
        driver.path("reverse", Acceptance::Required, &path, &mut reversed);
        let reverse = driver
            .cap_proposal(&reversed, CapPass::Curved)
            .expect("reversed cap");
        for (proposal, start, end) in [
            (forward, ends[0].0, ends[1].0),
            (reverse, ends[1].0, ends[0].0),
        ] {
            let shape = Shape::from_path(&proposal).unwrap();
            assert_eq!(shape.segs.len(), 5);
            assert_eq!(shape.segs[0], line_seg(start, end));
        }
        driver.pending_caps[0].neighbors[0] = nodes::NodeId(10);
        assert!(driver.cap_proposal(&reversed, CapPass::Curved).is_none());
    }

    #[test]
    fn mixed_cap_keeps_its_straight_flank_in_both_windings() {
        use super::super::refine::RasterTarget;
        use kurbo::{Shape as _, Vec2};

        let p = Point::new;
        let (left, right, joint) = (p(6., 4.), p(27., 4.), p(16., 25.));
        let (a, b) = (p(14.25, 25.), p(17.25, 25.));
        let (c1, c2) = (p(20., 20.), p(27., 15.));
        let contour = FittedContour {
            segs: vec![
                [joint, c1, c2, right],
                line_seg(right, left),
                line_seg(left, joint),
            ],
            is_line: vec![false, true, true],
            joint_kind: vec![SplitKind::Corner; 3],
        };
        let path = super::super::fit::contour_to_bezpath(&contour);
        let mut source = BezPath::new();
        source.move_to(a);
        source.line_to(b);
        source.curve_to(c1, c2, right);
        source.line_to(left);
        source.close_path();
        let img = image::GrayImage::from_fn(34, 32, |x, y| {
            let mut ink = 0;
            for iy in 0..4 {
                for ix in 0..4 {
                    let point = p(
                        x as f64 + (ix as f64 + 0.5) / 4.,
                        32. - y as f64 - (iy as f64 + 0.5) / 4.,
                    );
                    ink += u32::from(source.winding(point) != 0);
                }
            }
            image::Luma([255 - (255 * ink / 16) as u8])
        });
        let mut driver = PassDriver::unsourced();
        driver.enter(
            "fit_sections",
            &contour,
            nodes::selected_nodes(&contour.joint_kind),
        );
        driver.pending_caps.push(super::super::fit::caps::Cap {
            joint: nodes::NodeId(0),
            neighbors: [nodes::NodeId(2), nodes::NodeId(1)],
            curve_handles: None,
            raster: RasterTarget::new(&img, false, 1.),
            ends: [(a, (left - a).normalize()), (b, (c1 - b).normalize())],
        });
        assert!(driver.cap_proposal(&path, CapPass::Curved).is_none());
        let mixed = |grid, structure_grid| CapPass::Mixed {
            grid,
            structure_grid,
        };
        // Both cap endpoints round to the same coarse-grid point.
        assert!(driver.cap_proposal(&path, mixed(16., 0.)).is_none());
        for (pass, ends) in [
            (mixed(0., 0.), [a, b]),
            (mixed(1., 0.), [p(14., 25.), p(17., 25.)]),
            (mixed(0.25, 1.), [p(14., 25.), p(17., 25.)]),
        ] {
            let result = driver.cap_proposal(&path, pass).unwrap();
            let shape = Shape::from_path(&result).unwrap();
            assert_eq!(shape.segs[0], line_seg(ends[0], ends[1]));
            assert_eq!(shape.segs[3], line_seg(left, ends[0]));
            assert_eq!(shape.segs[1][2], c2);
            assert_eq!(shape.segs[2], line_seg(right, left));
        }
        let mut reversed = path.reverse_subpaths();
        driver.path("reverse", Acceptance::Required, &path, &mut reversed);
        let result = driver.cap_proposal(&reversed, mixed(0., 0.)).unwrap();
        let shape = Shape::from_path(&result).unwrap();
        assert_eq!(shape.segs[0], line_seg(b, a));
        assert_eq!(shape.segs[1], line_seg(a, left));

        // A short line between the cap and a nearby corner cannot explain
        // the three rows of flank evidence, even with identical cap pixels.
        let mut short = Shape::from_path(&reversed).unwrap();
        short.segs[0] = line_seg(joint, a + Vec2::new(-0.5, -1.));
        assert!(
            driver
                .cap_proposal(&short.to_path(), mixed(0., 0.))
                .is_none()
        );
    }

    #[test]
    fn traced_contour_has_one_node_per_segment() {
        let points: Vec<(f64, f64)> = (0..1024)
            .map(|i| {
                let a = i as f64 / 1024.0 * TAU;
                (300.0 + 100.0 * a.cos(), 300.0 + 100.0 * a.sin())
            })
            .collect();
        let contour = super::super::subpixel::SubpixelContour { points };
        let mut driver = PassDriver::unsourced();
        let path = super::super::fit::trace_contour_driven(
            &contour,
            0.5,
            &crate::TraceOptions::default(),
            None,
            0.0,
            &mut driver,
        );
        let shape = Shape::from_path(&path).unwrap();
        let tags = driver.tags().unwrap();
        assert_eq!(tags.node.len(), shape.segs.len());
        assert_eq!(tags.is_line, shape.is_line);
        let mut seen = ids(&tags.node);
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), tags.node.len(), "node ids are unique");
    }

    #[test]
    fn removed_feature_is_restored() {
        // The pass replaces two quarter arcs by one chord: the source
        // half circle is then up to 100 px from the outline.
        let mut driver = driver();
        let before = circle_cubics();
        let result = driver.fitted(
            "cut",
            Acceptance::PerSegment,
            circle_cubics(),
            |mut c| {
                let chord = line_seg(c.segs[0][0], c.segs[1][3]);
                c.segs.splice(0..2, [chord]);
                c.is_line.splice(0..2, [true]);
                c.joint_kind.remove(1);
                c
            },
        );
        assert_eq!(result.segs, before.segs);
        assert_eq!(result.is_line, before.is_line);
        assert_eq!(result.joint_kind.len(), 4);
    }

    #[test]
    fn required_pass_is_kept_and_the_budget_takes_its_deviation() {
        let mut drivers = [driver()];
        let path = super::super::fit::contour_to_bezpath(&circle_cubics());
        // A required pass that moves the outline 3 px, more than the fit
        // tolerance.
        let shift = kurbo::Affine::translate((3.0, 0.0));
        let moved = run_paths(
            Some(&mut drivers),
            "required_shift",
            Acceptance::Required,
            std::slice::from_ref(&path),
            |paths| paths.iter().map(|p| shift * p).collect(),
        );
        assert_eq!(moved[0], shift * &path);
        // The budget is now the deviation of the moved outline (3 px at
        // the start of the first curve). A proposal that moves this
        // curve farther from the source is reverted; one that moves it
        // nearer is accepted.
        let mut nudge = |dx: f64, from: &[BezPath]| {
            run_paths(
                Some(&mut drivers),
                "nudge",
                Acceptance::PerSegment,
                from,
                |paths| {
                    let mut els = paths[0].elements().to_vec();
                    if let PathEl::CurveTo(c1, _, _) = &mut els[1] {
                        c1.x += dx;
                    }
                    vec![BezPath::from_vec(els)]
                },
            )
        };
        assert_eq!(nudge(2.0, &moved)[0], moved[0], "farther: reverted");
        assert_ne!(nudge(-2.0, &moved)[0], moved[0], "nearer: accepted");
    }

    #[test]
    fn path_and_segment_forms_agree() {
        let path = super::super::fit::contour_to_bezpath(&circle_cubics());
        let shape = Shape::from_path(&path).unwrap();
        assert!(shape == Shape::from_fitted(&circle_cubics()));
        assert_eq!(shape.to_path(), path);
    }

    /// A disc with a soft edge, as a grayscale image.
    fn disc_image(size: u32) -> Vec<u8> {
        let c = size as f64 / 2.0;
        let r = size as f64 * 0.3;
        (0..size * size)
            .map(|i| {
                let (x, y) = ((i % size) as f64 + 0.5, (i / size) as f64 + 0.5);
                let d = ((x - c).hypot(y - c * 0.9) - r).clamp(-0.5, 0.5);
                ((d + 0.5) * 255.0) as u8
            })
            .collect()
    }

    #[test]
    fn same_input_twice_gives_the_same_outline() {
        let opts = crate::TraceOptions::default();
        let a = crate::trace_gray(240, 240, disc_image(240), &opts).unwrap();
        let b = crate::trace_gray(240, 240, disc_image(240), &opts).unwrap();
        assert_eq!(a, b);
        assert!(!a.contours.is_empty());
    }

    /// A 200 px square with a quarter-arc round of radius `radii[i]` at
    /// corner `i`: four lines, each followed by its corner arc.
    fn rounded_square(radii: [f64; 4]) -> FittedContour {
        let corners = [
            Point::new(100.0, 100.0),
            Point::new(300.0, 100.0),
            Point::new(300.0, 300.0),
            Point::new(100.0, 300.0),
        ];
        let mut segs = Vec::new();
        let mut is_line = Vec::new();
        for i in 0..4 {
            let (a, b, c) =
                (corners[i], corners[(i + 1) % 4], corners[(i + 2) % 4]);
            let (r0, r1) = (radii[i], radii[(i + 1) % 4]);
            let (u, v) = ((b - a).normalize(), (c - b).normalize());
            let (start, end) = (b - u * r1, b + v * r1);
            segs.push(line_seg(a + u * r0, start));
            is_line.push(true);
            let k = 0.552_284_75 * r1;
            segs.push([start, start + u * k, end - v * k, end]);
            is_line.push(false);
        }
        FittedContour {
            segs,
            is_line,
            joint_kind: vec![SplitKind::Tangent; 8],
        }
    }

    #[test]
    fn only_the_corner_that_leaves_the_budget_keeps_its_round() {
        // The source has three corners with a 2 px round and one with a
        // 30 px round. The pass replaces every round by the sharp corner:
        // 0.8 px from the source at the small rounds, 12 px at the large.
        let radii = [2.0, 2.0, 2.0, 30.0];
        let before = rounded_square(radii);
        let source: Vec<(f64, f64)> = before
            .segs
            .iter()
            .flat_map(|seg| {
                let c = kurbo::CubicBez::new(seg[0], seg[1], seg[2], seg[3]);
                (0..64).map(move |i| {
                    let p = kurbo::ParamCurve::eval(&c, i as f64 / 64.0);
                    (p.x, p.y)
                })
            })
            .collect();
        let mut driver = PassDriver::new(&source, 1.0, FIT_TOLERANCE, false);
        let result = driver.fitted(
            "sharpen",
            Acceptance::PerSegment,
            rounded_square(radii),
            |_| {
                let sharp = rounded_square([0.0; 4]);
                FittedContour {
                    segs: sharp.segs.iter().step_by(2).copied().collect(),
                    is_line: vec![true; 4],
                    joint_kind: vec![SplitKind::Corner; 4],
                }
            },
        );
        let stat = &driver.guard.as_ref().unwrap().stats[0];
        assert_eq!((stat.units, stat.reverted), (4, 1));
        assert_eq!(result.is_line.iter().filter(|&&l| !l).count(), 1);
        assert_eq!(result.segs.len(), 5);
        let round = result.is_line.iter().position(|&l| !l).unwrap();
        // The kept round is the 30 px round of the outline before the
        // pass: its sixth segment.
        assert_eq!(result.segs[round], before.segs[5]);
        // The outline stays closed and continuous.
        for i in 0..5 {
            assert_eq!(result.segs[i][3], result.segs[(i + 1) % 5][0]);
        }
        // The other three corners are sharp.
        let sharp = result
            .segs
            .iter()
            .filter(|s| {
                [(100.0, 100.0), (300.0, 100.0), (300.0, 300.0)]
                    .contains(&(s[0].x, s[0].y))
            })
            .count();
        assert_eq!(sharp, 3);
    }

    #[test]
    fn corner_budget_follows_the_edge_softness() {
        // The pass of the test above, on the corner with the 30 px round:
        // the sharp corner is 12.4 px from the source there. A raster
        // with an edge softness of 2 px moves a right-angle corner by
        // 1.6 px, so the round is drawn and stays. With a softness of
        // 16 px the raster moves the corner by 12.8 px, so the source can
        // be a sharp corner and the pass is accepted.
        let radii = [2.0, 2.0, 2.0, 30.0];
        let before = rounded_square(radii);
        let source: Vec<(f64, f64)> = before
            .segs
            .iter()
            .flat_map(|seg| {
                let c = kurbo::CubicBez::new(seg[0], seg[1], seg[2], seg[3]);
                (0..64).map(move |i| {
                    let p = kurbo::ParamCurve::eval(&c, i as f64 / 64.0);
                    (p.x, p.y)
                })
            })
            .collect();
        let reverted = |edge_sigma: f64| {
            let mut driver =
                PassDriver::new(&source, 1.0, FIT_TOLERANCE, false)
                    .with_edge_softness(edge_sigma);
            driver.fitted(
                "sharpen",
                Acceptance::PerSegment,
                rounded_square(radii),
                |_| {
                    let sharp = rounded_square([0.0; 4]);
                    FittedContour {
                        segs: sharp.segs.iter().step_by(2).copied().collect(),
                        is_line: vec![true; 4],
                        joint_kind: vec![SplitKind::Corner; 4],
                    }
                },
            );
            driver
                .guard
                .as_ref()
                .unwrap()
                .stats
                .first()
                .map_or(0, |s| s.reverted)
        };
        assert_eq!(reverted(0.0), 1);
        assert_eq!(reverted(2.0), 1);
        assert_eq!(reverted(16.0), 0);
    }
}
