// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Corner accuracy on synthetic shapes with exact ground truth.
//!
//! Each shape is a polygon with known sharp corners, rendered with exact
//! area coverage at several sizes and Gaussian blur levels, then traced
//! with the default options (grid 0, so the output is not rounded). For
//! every true corner the test measures the distance to the nearest
//! on-curve point and the angle between the outline tangents at that point
//! and the true edges.
//!
//! `cargo test --release --test corner_accuracy -- --ignored --nocapture`
//! prints the whole table; `CORNER_ACCURACY_SHAPES=1` adds one row for
//! each shape.

use img2bez::kurbo::{
    CubicBez, Line, ParamCurve, ParamCurveNearest, PathSeg, Point, QuadBez,
    Vec2,
};
use img2bez::{TraceOptions, trace_gray};

/// Font units per em for the reported unit errors.
const EM: f64 = 1000.0;

/// A polygon in unit coordinates (y down), scaled by the shape size.
struct ShapeSpec {
    name: &'static str,
    vertices: Vec<(f64, f64)>,
    /// A right-angle vertex drawn as a round of this radius (px).
    round: Option<(usize, f64)>,
}

fn shapes() -> Vec<ShapeSpec> {
    let rot = |p: (f64, f64), deg: f64| {
        let (s, c) = deg.to_radians().sin_cos();
        let (x, y) = (p.0 - 0.5, p.1 - 0.5);
        (0.5 + 0.7 * (x * c - y * s), 0.5 + 0.7 * (x * s + y * c))
    };
    let square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    vec![
        ShapeSpec {
            name: "square",
            vertices: square.to_vec(),
            round: None,
        },
        ShapeSpec {
            name: "square rotated 20",
            vertices: square.iter().map(|&p| rot(p, 20.0)).collect(),
            round: None,
        },
        ShapeSpec {
            name: "triangle 30/60/90",
            vertices: vec![
                (0.0, 1.0),
                (0.0, 1.0 - 30f64.to_radians().tan()),
                (1.0, 1.0),
            ],
            round: None,
        },
        ShapeSpec {
            name: "chamfered rectangle",
            vertices: vec![
                (0.2, 0.0),
                (0.8, 0.0),
                (1.0, 0.2),
                (1.0, 0.8),
                (0.8, 1.0),
                (0.2, 1.0),
                (0.0, 0.8),
                (0.0, 0.2),
            ],
            round: None,
        },
        ShapeSpec {
            name: "diagonal meets bar",
            vertices: vec![
                (0.0, 0.0),
                (1.0, 0.0),
                (1.0, 0.18),
                (0.45, 1.0),
                (0.22, 1.0),
                (0.72, 0.18),
                (0.0, 0.18),
            ],
            round: None,
        },
        ShapeSpec {
            name: "round r=20 and sharp",
            vertices: vec![(0.0, 0.0), (1.0, 0.0), (1.0, 0.6), (0.0, 0.6)],
            round: Some((1, 20.0)),
        },
    ]
}

/// A shape placed in an image: pixel-space vertices (y down).
struct Placed {
    vertices: Vec<Point>,
    round: Option<(usize, f64)>,
    width: u32,
    height: u32,
}

impl Placed {
    fn new(spec: &ShapeSpec, size: f64) -> Self {
        // A margin that is not a whole number of pixels, so edges do not
        // sit on pixel boundaries.
        let margin = (0.15 * size).max(12.0) + 0.37;
        let vertices = spec
            .vertices
            .iter()
            .map(|&(x, y)| Point::new(margin + x * size, margin + y * size))
            .collect();
        let side = (size + 2.0 * margin).ceil() as u32;
        Self {
            vertices,
            round: spec.round,
            width: side,
            height: side,
        }
    }

    /// Unit vectors from vertex `i` along its two edges.
    fn arms(&self, i: usize) -> (Vec2, Vec2) {
        let n = self.vertices.len();
        let v = self.vertices[i];
        (
            (self.vertices[(i + n - 1) % n] - v).normalize(),
            (self.vertices[(i + 1) % n] - v).normalize(),
        )
    }

    fn inside(&self, p: Point) -> bool {
        let n = self.vertices.len();
        let mut inside = false;
        for i in 0..n {
            let (a, b) = (self.vertices[i], self.vertices[(i + 1) % n]);
            if (a.y > p.y) != (b.y > p.y)
                && p.x < a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x)
            {
                inside = !inside;
            }
        }
        if inside && let Some((i, r)) = self.round {
            let (e1, e2) = self.arms(i);
            let d = p - self.vertices[i];
            let (u, v) = (d.dot(e1), d.dot(e2));
            if u < r && v < r && (u - r).powi(2) + (v - r).powi(2) > r * r {
                return false;
            }
        }
        inside
    }

    /// Exact-coverage render (8x8 samples on boundary pixels), then a
    /// Gaussian blur of `sigma` px.
    fn render(&self, sigma: f64) -> Vec<u8> {
        let (w, h) = (self.width as usize, self.height as usize);
        let mut cov = vec![0.0f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f64, y as f64);
                let probes = [
                    (fx, fy),
                    (fx + 1.0, fy),
                    (fx, fy + 1.0),
                    (fx + 1.0, fy + 1.0),
                    (fx + 0.5, fy + 0.5),
                ];
                let hits = probes
                    .iter()
                    .filter(|&&(px, py)| self.inside(Point::new(px, py)))
                    .count();
                cov[y * w + x] = match hits {
                    0 => 0.0,
                    5 => 1.0,
                    _ => {
                        let mut ink = 0;
                        for sy in 0..8 {
                            for sx in 0..8 {
                                let p = Point::new(
                                    fx + (sx as f64 + 0.5) / 8.0,
                                    fy + (sy as f64 + 0.5) / 8.0,
                                );
                                ink += usize::from(self.inside(p));
                            }
                        }
                        ink as f64 / 64.0
                    }
                };
            }
        }
        if sigma > 0.0 {
            cov = blur(&cov, w, h, sigma);
        }
        cov.iter()
            .map(|c| (255.0 * (1.0 - c)).round() as u8)
            .collect()
    }
}

/// Separable Gaussian blur with the kernel cut at 4 sigma.
fn blur(src: &[f64], w: usize, h: usize, sigma: f64) -> Vec<f64> {
    let radius = (4.0 * sigma).ceil() as isize;
    let kernel: Vec<f64> = (-radius..=radius)
        .map(|k| (-(k as f64).powi(2) / (2.0 * sigma * sigma)).exp())
        .collect();
    let total: f64 = kernel.iter().sum();
    let pass = |src: &[f64], horizontal: bool| -> Vec<f64> {
        let mut out = vec![0.0; w * h];
        for y in 0..h as isize {
            for x in 0..w as isize {
                let mut acc = 0.0;
                for (ki, k) in (-radius..=radius).enumerate() {
                    let (sx, sy) = if horizontal {
                        ((x + k).clamp(0, w as isize - 1), y)
                    } else {
                        (x, (y + k).clamp(0, h as isize - 1))
                    };
                    acc += kernel[ki] * src[sy as usize * w + sx as usize];
                }
                out[y as usize * w + x as usize] = acc / total;
            }
        }
        out
    };
    pass(&pass(src, true), false)
}

/// An on-curve point of the traced outline, in image pixels (y down),
/// with the directions of the outline arriving at it and leaving it.
struct Node {
    at: Point,
    arriving: Vec2,
    leaving: Vec2,
}

struct Traced {
    nodes: Vec<Node>,
    segments: Vec<PathSeg>,
}

fn trace(placed: &Placed, sigma: f64) -> Traced {
    let mut opts = TraceOptions::default();
    opts.em_height = EM;
    opts.grid = 0;
    let outline =
        trace_gray(placed.width, placed.height, placed.render(sigma), &opts)
            .expect("the shape traces");
    let k = placed.height as f64 / EM;
    let px = |p: Point| Point::new(p.x * k, placed.height as f64 - p.y * k);
    let mut nodes = Vec::new();
    let mut segments = Vec::new();
    for path in outline.to_bezpaths() {
        let segs: Vec<PathSeg> = path
            .segments()
            .map(|s| match s {
                PathSeg::Line(l) => {
                    PathSeg::Line(Line::new(px(l.p0), px(l.p1)))
                }
                PathSeg::Quad(q) => {
                    PathSeg::Quad(QuadBez::new(px(q.p0), px(q.p1), px(q.p2)))
                }
                PathSeg::Cubic(c) => PathSeg::Cubic(CubicBez::new(
                    px(c.p0),
                    px(c.p1),
                    px(c.p2),
                    px(c.p3),
                )),
            })
            .filter(|s| (s.end() - s.start()).hypot() > 1e-9)
            .collect();
        let n = segs.len();
        // Direction of a segment at an end, from its control polygon.
        let direction = |s: &PathSeg, at_start: bool| -> Vec2 {
            let pts: Vec<Point> = match s {
                PathSeg::Line(l) => vec![l.p0, l.p1],
                PathSeg::Quad(q) => vec![q.p0, q.p1, q.p2],
                PathSeg::Cubic(c) => vec![c.p0, c.p1, c.p2, c.p3],
            };
            let m = pts.len();
            (1..m)
                .map(|j| {
                    if at_start {
                        pts[j] - pts[0]
                    } else {
                        pts[m - 1] - pts[m - 1 - j]
                    }
                })
                .find(|d| d.hypot() > 1e-6)
                .unwrap_or(Vec2::new(1.0, 0.0))
                .normalize()
        };
        for i in 0..n {
            nodes.push(Node {
                at: segs[i].start(),
                arriving: direction(&segs[(i + n - 1) % n], false),
                leaving: direction(&segs[i], true),
            });
        }
        segments.extend(segs);
    }
    Traced { nodes, segments }
}

/// Angle (degrees) between two undirected lines.
fn line_angle(a: Vec2, b: Vec2) -> f64 {
    let angle = a.cross(b).atan2(a.dot(b)).abs().to_degrees();
    angle.min(180.0 - angle)
}

#[derive(Default, Clone, Copy)]
struct Stats {
    corners: usize,
    position_sum: f64,
    position_max: f64,
    /// Signed offset along the bisector of the wedge, positive toward the
    /// inside of the corner angle.
    inward_sum: f64,
    tangent_sum: f64,
    tangent_max: f64,
}

impl Stats {
    fn add(&mut self, other: &Stats) {
        self.corners += other.corners;
        self.position_sum += other.position_sum;
        self.position_max = self.position_max.max(other.position_max);
        self.inward_sum += other.inward_sum;
        self.tangent_sum += other.tangent_sum;
        self.tangent_max = self.tangent_max.max(other.tangent_max);
    }

    fn position_mean(&self) -> f64 {
        self.position_sum / self.corners.max(1) as f64
    }

    fn inward_mean(&self) -> f64 {
        self.inward_sum / self.corners.max(1) as f64
    }

    fn tangent_mean(&self) -> f64 {
        self.tangent_sum / self.corners.max(1) as f64
    }
}

/// Corner errors of one traced shape, and for a shape with a drawn round
/// the distance (px) from the middle of the round to the outline.
fn measure(placed: &Placed, traced: &Traced) -> (Stats, Option<f64>) {
    let mut stats = Stats::default();
    let mut round_gap = None;
    for (i, &v) in placed.vertices.iter().enumerate() {
        let (e1, e2) = placed.arms(i);
        if let Some((ri, r)) = placed.round
            && ri == i
        {
            let bisector = (e1 + e2).normalize();
            let center = v + bisector * (r * std::f64::consts::SQRT_2);
            let apex = center - bisector * r;
            let gap = traced
                .segments
                .iter()
                .map(|s| s.nearest(apex, 1e-6).distance_sq.sqrt())
                .fold(f64::INFINITY, f64::min);
            round_gap = Some(gap);
            continue;
        }
        let node = traced
            .nodes
            .iter()
            .min_by(|a, b| (a.at - v).hypot().total_cmp(&(b.at - v).hypot()))
            .expect("the outline has points");
        let position = (node.at - v).hypot();
        let inward = (node.at - v).dot((e1 + e2).normalize());
        let tangent = line_angle(node.arriving, e1)
            .max(line_angle(node.leaving, e2))
            .min(
                line_angle(node.arriving, e2).max(line_angle(node.leaving, e1)),
            );
        stats.corners += 1;
        stats.position_sum += position;
        stats.position_max = stats.position_max.max(position);
        stats.inward_sum += inward;
        stats.tangent_sum += tangent;
        stats.tangent_max = stats.tangent_max.max(tangent);
    }
    (stats, round_gap)
}

/// Shape sizes (px). The smallest is below the low-resolution limit of
/// the preprocessing, so the tracer upscales it first.
const SIZES: [f64; 4] = [150.0, 300.0, 600.0, 900.0];
/// Gaussian blur levels (sigma, px).
const BLURS: [f64; 3] = [0.0, 1.0, 2.0];

/// Largest accepted mean corner position error (px). The image that the
/// tracer upscales has its corners spread by the upscale and by the blur
/// times the upscale factor.
fn position_limit(size: f64, sigma: f64) -> f64 {
    if size < 200.0 {
        0.25 + 0.2 * sigma
    } else {
        0.25
    }
}

/// Largest accepted mean tangent error (degrees).
fn tangent_limit(size: f64, sigma: f64) -> f64 {
    if size < 200.0 && sigma > 0.0 {
        6.0
    } else {
        0.5
    }
}

/// Largest accepted distance (px) from the middle of the drawn round to
/// the outline. A squared-off round of radius 20 px leaves a gap of
/// 20 * (sqrt(2) - 1) = 8.3 px there.
const ROUND_GAP_LIMIT_PX: f64 = 3.0;

/// Trace every shape at the given sizes and blur levels, print one table
/// row for each combination and return the limits that a row exceeds.
fn run(sizes: &[f64], blurs: &[f64]) -> Vec<String> {
    let specs = shapes();
    println!(
        "{:>5} {:>4} {:>7} | {:>8} {:>8} {:>8} {:>8} | {:>8} {:>7} | {:>9}",
        "size",
        "blur",
        "corners",
        "pos mean",
        "pos max",
        "inward",
        "units",
        "tan mean",
        "tan max",
        "round gap"
    );
    let mut failures = Vec::new();
    for &size in sizes {
        for &sigma in blurs {
            let mut total = Stats::default();
            let mut round_gap: Option<f64> = None;
            let mut units_per_px = 0.0;
            for spec in &specs {
                let placed = Placed::new(spec, size);
                units_per_px = EM / placed.height as f64;
                let traced = trace(&placed, sigma);
                let (stats, gap) = measure(&placed, &traced);
                if std::env::var("CORNER_ACCURACY_SHAPES").is_ok() {
                    println!(
                        "      {:<22} pos mean {:.3} max {:.3} inward {:+.3} \
                         tan mean {:.2} max {:.2}",
                        spec.name,
                        stats.position_mean(),
                        stats.position_max,
                        stats.inward_mean(),
                        stats.tangent_mean(),
                        stats.tangent_max,
                    );
                }
                total.add(&stats);
                if gap.is_some() {
                    round_gap = gap;
                }
            }
            println!(
                "{:>5} {:>4} {:>7} | {:>8.3} {:>8.3} {:>+8.3} {:>8.3} | \
                 {:>8.2} {:>7.2} | {:>9.3}",
                size,
                sigma,
                total.corners,
                total.position_mean(),
                total.position_max,
                total.inward_mean(),
                total.position_mean() * units_per_px,
                total.tangent_mean(),
                total.tangent_max,
                round_gap.unwrap_or(f64::NAN),
            );
            let limit = position_limit(size, sigma);
            if total.position_mean() > limit {
                failures.push(format!(
                    "size {size} blur {sigma}: mean corner error {:.3} px \
                     is above {limit:.3} px",
                    total.position_mean()
                ));
            }
            let limit = tangent_limit(size, sigma);
            if total.tangent_mean() > limit {
                failures.push(format!(
                    "size {size} blur {sigma}: mean tangent error {:.2} deg \
                     is above {limit} deg",
                    total.tangent_mean()
                ));
            }
            if let Some(gap) = round_gap
                && gap > ROUND_GAP_LIMIT_PX
            {
                failures.push(format!(
                    "size {size} blur {sigma}: the drawn round is {gap:.2} px \
                     from the outline"
                ));
            }
        }
    }
    failures
}

#[test]
fn sharp_corners_are_reconstructed() {
    // One size, without and with blur. The whole table is in
    // `corner_accuracy_table`.
    let failures = run(&[300.0], &[0.0, 1.0]);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The whole table. A debug build needs several minutes for it:
/// `cargo test --release --test corner_accuracy -- --ignored --nocapture`.
#[test]
#[ignore = "slow in a debug build; run with --release"]
fn corner_accuracy_table() {
    let failures = run(&SIZES, &BLURS);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn signed_field_keeps_sharp_corners() {
    // The 30/60/90 triangle as an exact signed distance field (positive
    // inside). A field has no raster softness; the corners must stay.
    let spec = &shapes()[2];
    let placed = Placed::new(spec, 300.0);
    let (w, h) = (placed.width as usize, placed.height as usize);
    let n = placed.vertices.len();
    let field: Vec<f32> = (0..w * h)
        .map(|i| {
            let p = Point::new((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
            let d = (0..n)
                .map(|k| {
                    let (a, b) =
                        (placed.vertices[k], placed.vertices[(k + 1) % n]);
                    Line::new(a, b).nearest(p, 1e-9).distance_sq.sqrt()
                })
                .fold(f64::INFINITY, f64::min);
            (if placed.inside(p) { d } else { -d }) as f32
        })
        .collect();
    let mut opts = TraceOptions::default();
    opts.em_height = h as f64;
    opts.grid = 0;
    let outline =
        img2bez::trace_sdf(w, h, &field, 1, &opts).expect("the field traces");
    let on_curve: Vec<Point> = outline
        .contours
        .iter()
        .flat_map(|c| c.points.iter())
        .filter(|p| !p.kind.is_off_curve())
        .map(|p| Point::new(p.x, p.y))
        .collect();
    for v in &placed.vertices {
        // The outline is y up. The field has its samples at the pixel
        // centers, so the outline can sit half a pixel off the vertex.
        let expect = Point::new(v.x, h as f64 - v.y);
        let d = on_curve
            .iter()
            .map(|p| (*p - expect).hypot())
            .fold(f64::INFINITY, f64::min);
        assert!(d < 1.5, "corner {v:?} is {d:.2} px from an outline point");
    }
}
