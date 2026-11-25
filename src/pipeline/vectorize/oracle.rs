// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Source oracle: a report-only measure of how far an outline is from the
//! RAW sub-pixel iso-contour (before resampling and smoothing), and a
//! deviation ledger that records this measure after every geometry pass.
//!
//! The pipeline uses several other deviation measures (distance to the
//! smoothed samples, raster band loss, distance to the fitted outline).
//! The oracle measures every pass against one fixed reference, so a pass
//! that moves a curve off the ink shows as an increase at that pass.
//!
//! `IMG2BEZ_DEBUG_ORACLE=1` enables the ledger. It then prints one line
//! per pass per contour to stderr and, when `IMG2BEZ_LOG_DECISIONS` is
//! set, appends one `source_oracle` JSONL record per contour. The ledger
//! only reads geometry: output is identical with and without it.
//!
//! Distances are in source pixels. The ledger also reports font units
//! (the trace's em space, `units_per_px` font units per pixel).

use std::sync::OnceLock;

use kurbo::{BezPath, PathSeg, Point};

use super::fit::{FittedContour, GAUSSIAN_SUPPORT_SIGMAS, SplitKind};

/// Maximum spacing (px) of the sample points on both curves.
pub(super) const SAMPLE_STEP: f64 = 0.25;

/// Side (px) of a [`SegmentGrid`] cell.
const CELL_SIZE: f64 = 2.0;

/// Half-width (samples of the fit target) of the window around a corner
/// split in which the fit-target deviation is taken.
const CORNER_WINDOW: usize = 3;

/// A pass raised the contour's maximum deviation by more than this (px)
/// when the stderr report marks it.
const REPORT_INCREASE_PX: f64 = 0.5;

/// Edge softness (px) of a boundary that marching squares reads from an
/// exact field: the bilinear reading spreads an edge over one cell, and a
/// box one cell wide has the standard deviation `1 / sqrt(12)`.
pub(crate) const GRID_EDGE_SOFTNESS: f64 = 0.288_675_134_594_812_9;

/// Distance (px) from a sharp corner of the source to the iso-contour of
/// its raster, for a raster with edge softness `edge_sigma` (the standard
/// deviation, px, of the Gaussian that the ink edges are spread with) and
/// a corner where the boundary turns by `turn` (radians).
///
/// The coverage of a blurred wedge is 0.5 on the bisector at a distance
/// that has closed forms in three cases, with `t = tan(turn / 2)`:
///
/// * a small turn: the coverage at the vertex is `0.5 - turn / (2 pi)` and
///   the coverage slope of a straight edge is `1 / (sigma sqrt(2 pi))`, so
///   the distance is `sigma turn / sqrt(2 pi) = 0.80 sigma t`;
/// * a right angle: `Phi(d / (sigma sqrt 2))^2 = 0.5`, so `0.77 sigma t`;
/// * a narrow wedge: the wedge is a strip of width `2 d / t` there, with
///   coverage 0.5 at the width `1.35 sigma`, so `0.67 sigma t`.
///
/// `sqrt(2 / pi) sigma t` (0.80) is an upper bound for all turns. A corner
/// that retreats by more than the support of the kernel has no ink left
/// to measure, so the distance is cut there.
pub(super) fn corner_retreat(edge_sigma: f64, turn: f64) -> f64 {
    let half = (turn.abs() / 2.0).min(std::f64::consts::FRAC_PI_2);
    let slope = std::f64::consts::FRAC_2_PI.sqrt() * half.tan();
    edge_sigma * slope.min(GAUSSIAN_SUPPORT_SIGMAS)
}

/// True when `IMG2BEZ_DEBUG_ORACLE` is set to a value other than `0`.
/// Read once per process.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("IMG2BEZ_DEBUG_ORACLE")
            .is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// Line pieces bucketed in a uniform grid for nearest-distance queries.
pub(super) struct SegmentGrid {
    pub(super) pieces: Vec<[Point; 2]>,
    x0: f64,
    y0: f64,
    nx: usize,
    ny: usize,
    /// Start of each cell's run in `items` (CSR layout, `nx * ny + 1`).
    offsets: Vec<usize>,
    /// Piece indices, grouped by cell.
    items: Vec<u32>,
}

impl SegmentGrid {
    pub(super) fn new(pieces: Vec<[Point; 2]>) -> Self {
        let mut x0 = f64::INFINITY;
        let mut y0 = f64::INFINITY;
        let mut x1 = f64::NEG_INFINITY;
        let mut y1 = f64::NEG_INFINITY;
        for p in pieces.iter().flatten() {
            x0 = x0.min(p.x);
            y0 = y0.min(p.y);
            x1 = x1.max(p.x);
            y1 = y1.max(p.y);
        }
        if pieces.is_empty() {
            (x0, y0, x1, y1) = (0.0, 0.0, 0.0, 0.0);
        }
        let nx = (((x1 - x0) / CELL_SIZE).floor() as usize + 1).max(1);
        let ny = (((y1 - y0) / CELL_SIZE).floor() as usize + 1).max(1);
        let mut grid = Self {
            pieces,
            x0,
            y0,
            nx,
            ny,
            offsets: vec![0; nx * ny + 1],
            items: Vec::new(),
        };
        // Two passes over the pieces: count per cell, then fill.
        for i in 0..grid.pieces.len() {
            let (cx0, cy0, cx1, cy1) = grid.cell_range(i);
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    grid.offsets[cy * nx + cx + 1] += 1;
                }
            }
        }
        for c in 0..nx * ny {
            grid.offsets[c + 1] += grid.offsets[c];
        }
        let mut fill = grid.offsets.clone();
        grid.items = vec![0; grid.offsets[nx * ny]];
        for i in 0..grid.pieces.len() {
            let (cx0, cy0, cx1, cy1) = grid.cell_range(i);
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    let c = cy * nx + cx;
                    grid.items[fill[c]] = i as u32;
                    fill[c] += 1;
                }
            }
        }
        grid
    }

    fn cell_of(&self, p: Point) -> (isize, isize) {
        (
            ((p.x - self.x0) / CELL_SIZE).floor() as isize,
            ((p.y - self.y0) / CELL_SIZE).floor() as isize,
        )
    }

    fn cell_range(&self, i: usize) -> (usize, usize, usize, usize) {
        let [a, b] = self.pieces[i];
        let clamp_x = |v: isize| v.clamp(0, self.nx as isize - 1) as usize;
        let clamp_y = |v: isize| v.clamp(0, self.ny as isize - 1) as usize;
        let (ax, ay) = self.cell_of(a);
        let (bx, by) = self.cell_of(b);
        (
            clamp_x(ax.min(bx)),
            clamp_y(ay.min(by)),
            clamp_x(ax.max(bx)),
            clamp_y(ay.max(by)),
        )
    }

    /// Distance from `p` to the nearest piece; infinity when empty.
    pub(super) fn nearest(&self, p: Point) -> f64 {
        self.nearest_indexed(p).0
    }

    /// Distance from `p` to the nearest piece and the index of that piece;
    /// infinity when empty.
    pub(super) fn nearest_indexed(&self, p: Point) -> (f64, usize) {
        if self.pieces.is_empty() {
            return (f64::INFINITY, 0);
        }
        let (cx, cy) = self.cell_of(p);
        let (nx, ny) = (self.nx as isize, self.ny as isize);
        // Rings beyond this radius hold no cells of the grid.
        let max_ring = cx.max(nx - 1 - cx).max(cy).max(ny - 1 - cy).max(0);
        let mut best2 = f64::INFINITY;
        let mut best = 0usize;
        for r in 0..=max_ring {
            for gy in (cy - r).max(0)..=(cy + r).min(ny - 1) {
                let edge_row = gy == cy - r || gy == cy + r;
                let mut gx = (cx - r).max(0);
                while gx <= (cx + r).min(nx - 1) {
                    let c = gy as usize * self.nx + gx as usize;
                    for &i in &self.items[self.offsets[c]..self.offsets[c + 1]]
                    {
                        let [a, b] = self.pieces[i as usize];
                        let d2 = point_segment_dist2(p, a, b);
                        if d2 < best2 {
                            best2 = d2;
                            best = i as usize;
                        }
                    }
                    // Interior rows of the ring visit only its two ends.
                    gx = if edge_row || gx >= cx + r {
                        gx + 1
                    } else {
                        (cx + r).max(gx + 1)
                    };
                }
            }
            // Every unvisited piece lies wholly in cells at ring r + 1 or
            // farther, so more than r * CELL_SIZE away.
            let reach = r as f64 * CELL_SIZE;
            if best2 <= reach * reach {
                break;
            }
        }
        (best2.sqrt(), best)
    }
}

fn point_segment_dist2(p: Point, a: Point, b: Point) -> f64 {
    let ab = b - a;
    let len2 = ab.hypot2();
    let t = if len2 < 1e-18 {
        0.0
    } else {
        ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
    };
    (p - (a + ab * t)).hypot2()
}

/// Split each piece so no piece is longer than [`SAMPLE_STEP`].
pub(super) fn densify(pieces: &[[Point; 2]]) -> Vec<[Point; 2]> {
    let mut out = Vec::with_capacity(pieces.len());
    for &[a, b] in pieces {
        let k = ((b - a).hypot() / SAMPLE_STEP).ceil().max(1.0) as usize;
        let mut prev = a;
        for j in 1..=k {
            let q = if j == k {
                b
            } else {
                a.lerp(b, j as f64 / k as f64)
            };
            out.push([prev, q]);
            prev = q;
        }
    }
    out
}

/// Pieces of a closed polyline.
fn ring_pieces(points: &[Point]) -> Vec<[Point; 2]> {
    let n = points.len();
    (0..n).map(|i| [points[i], points[(i + 1) % n]]).collect()
}

/// Line pieces of a cubic, sampled finely enough that the polyline stays
/// within a small fraction of [`SAMPLE_STEP`] of the curve.
pub(super) fn cubic_pieces(seg: &[Point; 4], out: &mut Vec<[Point; 2]>) {
    let hull = (seg[1] - seg[0]).hypot()
        + (seg[2] - seg[1]).hypot()
        + (seg[3] - seg[2]).hypot();
    let k = ((hull / SAMPLE_STEP).ceil() as usize).clamp(4, 4096);
    let cubic = kurbo::CubicBez::new(seg[0], seg[1], seg[2], seg[3]);
    let mut prev = seg[0];
    for j in 1..=k {
        let q = if j == k {
            seg[3]
        } else {
            kurbo::ParamCurve::eval(&cubic, j as f64 / k as f64)
        };
        out.push([prev, q]);
        prev = q;
    }
}

/// Directed distance statistics from one curve to another.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Directed {
    pub(crate) max: f64,
    /// Arc-length weighted mean.
    pub(crate) mean: f64,
}

/// Distances (px) between a candidate outline and the raw source boundary.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Deviation {
    /// From points on the candidate to the source boundary.
    pub(crate) forward: Directed,
    /// From points on the source boundary to the candidate; a dropped
    /// feature shows here.
    pub(crate) reverse: Directed,
}

impl Deviation {
    /// Symmetric (Hausdorff) maximum.
    pub(crate) fn max(&self) -> f64 {
        self.forward.max.max(self.reverse.max)
    }
}

/// Weighted directed statistics from `samples` (densified pieces) to the
/// curve held by `grid`.
fn directed(samples: &[[Point; 2]], grid: &SegmentGrid) -> Directed {
    let mut max = 0.0f64;
    let mut sum = 0.0;
    let mut total = 0.0;
    for &[a, b] in samples {
        let w = (b - a).hypot();
        let d = grid.nearest(a);
        max = max.max(d);
        sum += d * w;
        total += w;
    }
    Directed {
        max,
        mean: if total > 0.0 { sum / total } else { 0.0 },
    }
}

/// The raw source boundary of one contour, indexed for distance queries.
/// Built once per contour; every query reuses it.
pub(crate) struct SourceOracle {
    /// The pieces of the source ring: piece `i` joins ring points `i` and
    /// `i + 1`.
    pub(super) grid: SegmentGrid,
    /// The source boundary densified to [`SAMPLE_STEP`]: the sample set
    /// of the reverse direction.
    pub(super) samples: Vec<[Point; 2]>,
    /// The ring piece that each sample is a part of.
    pub(super) sample_piece: Vec<u32>,
}

impl SourceOracle {
    /// Index the raw closed iso-contour (y-up pixel space).
    pub(crate) fn new(points: &[(f64, f64)]) -> Self {
        let pts: Vec<Point> =
            points.iter().map(|&(x, y)| Point::new(x, y)).collect();
        let pieces = ring_pieces(&pts);
        let mut samples = Vec::with_capacity(pieces.len());
        let mut sample_piece = Vec::with_capacity(pieces.len());
        for (i, piece) in pieces.iter().enumerate() {
            let before = samples.len();
            samples.extend(densify(std::slice::from_ref(piece)));
            sample_piece.resize(samples.len(), i as u32);
            debug_assert!(samples.len() > before);
        }
        Self {
            grid: SegmentGrid::new(pieces),
            samples,
            sample_piece,
        }
    }

    /// Deviation of a candidate given as line pieces in pixel space.
    fn measure_pieces(&self, pieces: Vec<[Point; 2]>) -> Deviation {
        let samples = densify(&pieces);
        let candidate = SegmentGrid::new(pieces);
        Deviation {
            forward: directed(&samples, &self.grid),
            reverse: directed(&self.samples, &candidate),
        }
    }

    /// Deviation of a closed polyline in pixel space.
    pub(crate) fn measure_polyline(&self, points: &[(f64, f64)]) -> Deviation {
        let pts: Vec<Point> =
            points.iter().map(|&(x, y)| Point::new(x, y)).collect();
        self.measure_pieces(ring_pieces(&pts))
    }

    /// Deviation of a fitted contour in pixel space.
    pub(super) fn measure_fitted(&self, contour: &FittedContour) -> Deviation {
        let mut pieces = Vec::new();
        for (seg, &line) in contour.segs.iter().zip(&contour.is_line) {
            if line {
                pieces.push([seg[0], seg[3]]);
            } else {
                cubic_pieces(seg, &mut pieces);
            }
        }
        self.measure_pieces(pieces)
    }

    /// Deviation of a path whose coordinates are `units_per_px` times the
    /// pixel coordinates (1.0 for a pixel-space path).
    pub(crate) fn measure_path(
        &self,
        path: &BezPath,
        units_per_px: f64,
    ) -> Deviation {
        let k = 1.0 / units_per_px;
        let px = |p: Point| Point::new(p.x * k, p.y * k);
        let mut pieces = Vec::new();
        for seg in path.segments() {
            match seg {
                PathSeg::Line(l) => pieces.push([px(l.p0), px(l.p1)]),
                PathSeg::Quad(q) => {
                    let c = q.raise();
                    cubic_pieces(
                        &[px(c.p0), px(c.p1), px(c.p2), px(c.p3)],
                        &mut pieces,
                    );
                }
                PathSeg::Cubic(c) => cubic_pieces(
                    &[px(c.p0), px(c.p1), px(c.p2), px(c.p3)],
                    &mut pieces,
                ),
            }
        }
        self.measure_pieces(pieces)
    }
}

/// Deviation of the fit target (the resampled, smoothed samples) from the
/// raw boundary, overall and at the corner splits.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct TargetDeviation {
    pub(crate) all: Deviation,
    /// Corner splits measured.
    pub(crate) corners: usize,
    /// Largest and mean, over the corner splits, of the maximum distance
    /// from a fit-target sample within [`CORNER_WINDOW`] samples of the
    /// split to the raw boundary.
    pub(crate) corner_max: f64,
    pub(crate) corner_mean: f64,
}

/// Deviation after one named pass.
pub(crate) struct PassDeviation {
    pub(crate) pass: &'static str,
    pub(crate) deviation: Deviation,
}

/// Per-contour record of the source deviation after every pass.
pub(crate) struct ContourLedger {
    oracle: SourceOracle,
    /// Font units per source pixel.
    units_per_px: f64,
    pub(crate) target: Option<TargetDeviation>,
    pub(crate) passes: Vec<PassDeviation>,
}

impl ContourLedger {
    /// Start a ledger for the raw iso-contour `points` (pixel space).
    pub(crate) fn new(points: &[(f64, f64)], units_per_px: f64) -> Self {
        Self {
            oracle: SourceOracle::new(points),
            units_per_px,
            target: None,
            passes: Vec::new(),
        }
    }

    /// Record the fit target and its deviation at the corner splits
    /// (`splits` index into `smoothed`).
    pub(super) fn record_target(
        &mut self,
        smoothed: &[(f64, f64)],
        splits: &[super::fit::Split],
    ) {
        let n = smoothed.len();
        let mut corner_dev = Vec::new();
        if n > 0 {
            for s in splits.iter().filter(|s| s.kind == SplitKind::Corner) {
                let mut d = 0.0f64;
                for k in 0..=2 * CORNER_WINDOW {
                    let i = (s.idx + n + k - CORNER_WINDOW) % n;
                    let (x, y) = smoothed[i];
                    d = d.max(self.oracle.grid.nearest(Point::new(x, y)));
                }
                corner_dev.push(d);
            }
        }
        let corners = corner_dev.len();
        self.target = Some(TargetDeviation {
            all: self.oracle.measure_polyline(smoothed),
            corners,
            corner_max: corner_dev.iter().copied().fold(0.0, f64::max),
            corner_mean: if corners > 0 {
                corner_dev.iter().sum::<f64>() / corners as f64
            } else {
                0.0
            },
        });
    }

    /// Record a pixel-space fitted contour after `pass`.
    pub(super) fn record_fitted(
        &mut self,
        pass: &'static str,
        contour: &FittedContour,
    ) {
        let deviation = self.oracle.measure_fitted(contour);
        self.passes.push(PassDeviation { pass, deviation });
    }

    /// Record a path after `pass`; `in_units` is true for a font-unit path
    /// (cleanup stage), false for a pixel-space path (fit stage).
    pub(crate) fn record_path(
        &mut self,
        pass: &'static str,
        path: &BezPath,
        in_units: bool,
    ) {
        let scale = if in_units { self.units_per_px } else { 1.0 };
        let deviation = self.oracle.measure_path(path, scale);
        self.passes.push(PassDeviation { pass, deviation });
    }

    /// The pass with the largest increase of the symmetric maximum over
    /// the pass before it, with that increase (px). None with fewer than
    /// two passes.
    pub(crate) fn worst_pass(&self) -> Option<(&'static str, f64)> {
        self.passes
            .windows(2)
            .map(|w| (w[1].pass, w[1].deviation.max() - w[0].deviation.max()))
            .fold(None, |best: Option<(&'static str, f64)>, cur| match best {
                Some(b) if b.1 >= cur.1 => Some(b),
                _ => Some(cur),
            })
    }
}

fn num(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.4}")
    } else {
        "null".to_string()
    }
}

/// Print the ledgers to stderr and, when decision logging is on, append
/// one JSONL record per contour.
pub(crate) fn emit(ledgers: &[ContourLedger]) {
    let tag = std::env::var("IMG2BEZ_LOG_TAG").unwrap_or_default();
    let jsonl = crate::ml::mldata::enabled();
    for (ci, l) in ledgers.iter().enumerate() {
        let u = l.units_per_px;
        if let Some(t) = &l.target {
            eprintln!(
                "  oracle {tag} contour={ci} pass=fit_target \
                 fwd_max={:.3} fwd_mean={:.3} rev_max={:.3} rev_mean={:.3} \
                 corners={} corner_max={:.3} corner_mean={:.3} px",
                t.all.forward.max,
                t.all.forward.mean,
                t.all.reverse.max,
                t.all.reverse.mean,
                t.corners,
                t.corner_max,
                t.corner_mean,
            );
        }
        let mut prev: Option<f64> = None;
        for p in &l.passes {
            let d = &p.deviation;
            let delta = prev.map_or(0.0, |v| d.max() - v);
            let mark = if delta > REPORT_INCREASE_PX {
                " raised"
            } else {
                ""
            };
            eprintln!(
                "  oracle {tag} contour={ci} pass={} \
                 fwd_max={:.3} fwd_mean={:.3} rev_max={:.3} rev_mean={:.3} \
                 px max={:.2} units delta={:+.3} px{mark}",
                p.pass,
                d.forward.max,
                d.forward.mean,
                d.reverse.max,
                d.reverse.mean,
                d.max() * u,
                delta,
            );
            prev = Some(d.max());
        }
        let worst = l.worst_pass();
        if let (Some(last), Some((pass, inc))) = (l.passes.last(), worst) {
            eprintln!(
                "  oracle {tag} contour={ci} final_max={:.3} px \
                 ({:.2} units) final_mean={:.3} px worst_pass={pass} \
                 increase={:+.3} px",
                last.deviation.max(),
                last.deviation.max() * u,
                last.deviation.forward.mean,
                inc,
            );
        }
        if jsonl {
            crate::ml::mldata::log_json("source_oracle", &record(ci, l));
        }
    }
}

/// JSON body (without the tag and kind) of one contour's ledger.
fn record(ci: usize, l: &ContourLedger) -> String {
    let dev = |d: &Deviation| {
        format!(
            "\"fwd_max\":{},\"fwd_mean\":{},\"rev_max\":{},\"rev_mean\":{}",
            num(d.forward.max),
            num(d.forward.mean),
            num(d.reverse.max),
            num(d.reverse.mean)
        )
    };
    let mut s =
        format!("\"contour\":{ci},\"units_per_px\":{}", num(l.units_per_px));
    if let Some(t) = &l.target {
        s.push_str(&format!(
            ",\"target\":{{{},\"corners\":{},\"corner_max\":{},\
             \"corner_mean\":{}}}",
            dev(&t.all),
            t.corners,
            num(t.corner_max),
            num(t.corner_mean)
        ));
    }
    s.push_str(",\"passes\":[");
    for (i, p) in l.passes.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"pass\":\"{}\",{}}}",
            p.pass,
            dev(&p.deviation)
        ));
    }
    s.push(']');
    if let Some((pass, inc)) = l.worst_pass() {
        s.push_str(&format!(
            ",\"worst_pass\":\"{pass}\",\"worst_increase\":{}",
            num(inc)
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::geom::line_seg;
    use std::f64::consts::{FRAC_PI_2, TAU};

    fn circle_ring(n: usize, r: f64) -> Vec<(f64, f64)> {
        (0..n)
            .map(|i| {
                let a = i as f64 / n as f64 * TAU;
                (100.0 + r * a.cos(), 100.0 + r * a.sin())
            })
            .collect()
    }

    /// Four-cubic circle approximation (kappa handles).
    fn circle_cubics(r: f64) -> FittedContour {
        let k = 0.552_284_75 * r;
        let c = Point::new(100.0, 100.0);
        let segs = (0..4)
            .map(|q| {
                let a0 = q as f64 * FRAC_PI_2;
                let a1 = a0 + FRAC_PI_2;
                let p0 = c + kurbo::Vec2::new(a0.cos(), a0.sin()) * r;
                let p3 = c + kurbo::Vec2::new(a1.cos(), a1.sin()) * r;
                let t0 = kurbo::Vec2::new(-a0.sin(), a0.cos());
                let t1 = kurbo::Vec2::new(-a1.sin(), a1.cos());
                [p0, p0 + t0 * k, p3 - t1 * k, p3]
            })
            .collect();
        FittedContour {
            segs,
            is_line: vec![false; 4],
            joint_kind: vec![SplitKind::ExtremumX; 4],
            node: crate::pipeline::vectorize::nodes::selected_nodes(
                &[SplitKind::ExtremumX; 4],
            ),
        }
    }

    #[test]
    fn grid_nearest_matches_brute_force() {
        let ring = circle_ring(97, 40.0);
        let oracle = SourceOracle::new(&ring);
        let pts: Vec<Point> =
            ring.iter().map(|&(x, y)| Point::new(x, y)).collect();
        let pieces = ring_pieces(&pts);
        for i in 0..400 {
            let a = i as f64 * 0.37;
            let r = (i % 23) as f64 * 4.0;
            let p = Point::new(100.0 + r * a.cos(), 90.0 + r * a.sin());
            let brute = pieces
                .iter()
                .map(|&[a, b]| point_segment_dist2(p, a, b))
                .fold(f64::INFINITY, f64::min)
                .sqrt();
            assert!((oracle.grid.nearest(p) - brute).abs() < 1e-12);
        }
    }

    #[test]
    fn circle_polygon_against_its_fitted_cubics() {
        let r = 100.0;
        let oracle = SourceOracle::new(&circle_ring(2048, r));
        let d = oracle.measure_fitted(&circle_cubics(r));
        // The kappa approximation bulges by 2.7e-4 r at most.
        assert!(d.forward.max < 0.04, "forward max {}", d.forward.max);
        assert!(d.reverse.max < 0.04, "reverse max {}", d.reverse.max);
        assert!(d.forward.mean < d.forward.max + 1e-12);
        // The same cubics in font units measure the same.
        let path = super::super::fit::contour_to_bezpath(&circle_cubics(r)).0;
        let scaled = kurbo::Affine::scale(2.5) * &path;
        let e = oracle.measure_path(&scaled, 2.5);
        assert!((e.max() - d.max()).abs() < 1e-6);
        // A shifted circle reads its shift in both directions.
        let shifted = kurbo::Affine::translate((3.0, 0.0)) * &path;
        let s = oracle.measure_path(&shifted, 1.0);
        assert!((s.forward.max - 3.0).abs() < 0.05, "{}", s.forward.max);
        assert!((s.reverse.max - 3.0).abs() < 0.05, "{}", s.reverse.max);
    }

    #[test]
    fn dropped_corner_shows_in_the_reverse_direction() {
        // A 100 px square source; the candidate cuts one corner with a
        // chamfer whose legs are 30 px.
        let mut ring = Vec::new();
        let corners = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)];
        for i in 0..4 {
            let (ax, ay) = corners[i];
            let (bx, by) = corners[(i + 1) % 4];
            for k in 0..100 {
                let t = k as f64 / 100.0;
                ring.push((ax + (bx - ax) * t, ay + (by - ay) * t));
            }
        }
        let oracle = SourceOracle::new(&ring);
        let pts = [
            Point::new(0.0, 0.0),
            Point::new(70.0, 0.0),
            Point::new(100.0, 30.0),
            Point::new(100.0, 100.0),
            Point::new(0.0, 100.0),
        ];
        let segs: Vec<[Point; 4]> =
            (0..5).map(|j| line_seg(pts[j], pts[(j + 1) % 5])).collect();
        let cut = FittedContour {
            segs,
            is_line: vec![true; 5],
            joint_kind: vec![SplitKind::Corner; 5],
            node: crate::pipeline::vectorize::nodes::selected_nodes(
                &[SplitKind::Corner; 5],
            ),
        };
        let d = oracle.measure_fitted(&cut);
        // The chamfer's farthest point is its midpoint, 15 * sqrt(2) px
        // from the nearest source edge; the dropped corner (100, 0) is
        // 15 * sqrt(2) px from the chamfer.
        let expect = 15.0 * 2f64.sqrt();
        assert!((d.reverse.max - expect).abs() < 0.05, "{}", d.reverse.max);
        assert!((d.forward.max - 15.0).abs() < 0.05, "{}", d.forward.max);
        assert!(d.reverse.max > d.forward.max + 5.0);
    }

    #[test]
    fn ledger_names_the_pass_with_the_largest_increase() {
        let r = 50.0;
        let mut ledger = ContourLedger::new(&circle_ring(1024, r), 2.0);
        let good = circle_cubics(r);
        ledger.record_fitted("first", &good);
        let path = super::super::fit::contour_to_bezpath(&good).0;
        let moved = kurbo::Affine::translate((4.0, 0.0)) * &path;
        ledger.record_path(
            "second",
            &(kurbo::Affine::scale(2.0) * &path),
            true,
        );
        ledger.record_path(
            "third",
            &(kurbo::Affine::scale(2.0) * &moved),
            true,
        );
        let (pass, inc) = ledger.worst_pass().unwrap();
        assert_eq!(pass, "third");
        assert!((inc - 4.0).abs() < 0.1, "{inc}");
        let body = record(0, &ledger);
        assert!(body.contains("\"worst_pass\":\"third\""));
    }

    #[test]
    fn corner_retreat_follows_the_blurred_wedge() {
        let sigma = 2.0;
        assert_eq!(corner_retreat(sigma, 0.0), 0.0);
        assert_eq!(corner_retreat(0.0, 1.0), 0.0);
        // A right angle: the exact distance is 0.77 sigma, the bound is
        // sqrt(2 / pi) sigma = 0.80 sigma.
        let right = corner_retreat(sigma, FRAC_PI_2);
        assert!((right - 0.798 * sigma).abs() < 1e-3, "{right}");
        // The sign of the turn does not matter.
        assert_eq!(right, corner_retreat(sigma, -FRAC_PI_2));
        // A hairpin is cut at the support of the kernel.
        let hairpin = corner_retreat(sigma, std::f64::consts::PI);
        assert_eq!(hairpin, GAUSSIAN_SUPPORT_SIGMAS * sigma);
    }
}
