// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Output-constraint trace modes (see [`TraceMode`]): re-shape the finished
//! outline under a design constraint — every point smooth (organic, all-curve)
//! or every segment a straight line (polygonal). These run as a post-pass on
//! the finished [`Outline`], so they compose with any tracing settings.

use kurbo::{CubicBez, PathEl, PathSeg, Point, Vec2};

use crate::model::config::TraceMode;
use crate::model::outline::{Contour, Outline, OutlinePoint, PointKind};
use crate::pipeline::vectorize::refine::RasterTarget;

/// Flattening tolerance (font units) for `LineOnly`.
const LINE_TOL: f64 = 1.0;

/// Apply the output-shape constraint of `mode` to `outline`.
#[allow(dead_code)]
pub fn apply(
    outline: Outline,
    mode: TraceMode,
    keep_corner_deg: f64,
) -> Outline {
    apply_with_raster(outline, mode, keep_corner_deg, None, 1.0)
}

/// Apply the output-shape constraint of `mode` to `outline`, optionally using
/// the unblurred source raster (at `scale` em-units per pixel) to refit
/// handles in `SmoothG2` mode while optimizing curvature continuity.
pub(crate) fn apply_with_raster(
    outline: Outline,
    mode: TraceMode,
    keep_corner_deg: f64,
    raster: Option<&RasterTarget>,
    scale: f64,
) -> Outline {
    match mode {
        TraceMode::Default => outline,
        TraceMode::Smooth => Outline {
            contours: outline
                .contours
                .iter()
                .map(|c| smoothify(c, keep_corner_deg))
                .collect(),
        },
        TraceMode::SmoothG2 => Outline {
            contours: outline
                .contours
                .iter()
                .map(|c| smoothify_g2(c, raster, scale))
                .collect(),
        },
        TraceMode::LineOnly => Outline {
            contours: outline.contours.iter().map(linify).collect(),
        },
    }
}

/// The contour's segments as cubics (lines and quadratics raised).
fn cubic_segs(c: &Contour) -> Vec<[Point; 4]> {
    let bez = Outline {
        contours: vec![c.clone()],
    }
    .to_bezpaths()
    .pop()
    .unwrap_or_default();
    bez.segments()
        .map(|seg| {
            let cb = match seg {
                PathSeg::Cubic(c) => c,
                PathSeg::Quad(q) => q.raise(),
                PathSeg::Line(l) => CubicBez::new(
                    l.p0,
                    l.p0.lerp(l.p1, 1.0 / 3.0),
                    l.p0.lerp(l.p1, 2.0 / 3.0),
                    l.p1,
                ),
            };
            [cb.p0, cb.p1, cb.p2, cb.p3]
        })
        .collect()
}

/// Make on-curve points smooth cubic joins: at each vertex align both
/// handles to the averaged tangent (G1), preserving handle lengths;
/// lines become straight cubics that flow into their neighbours. A
/// vertex whose direction turns more than `keep_corner_deg` keeps its
/// corner: taper tips and hard junctions reverse direction, and
/// forcing them smooth inverts the outline into loops.
fn smoothify(c: &Contour, keep_corner_deg: f64) -> Contour {
    let mut segs = cubic_segs(c);
    let n = segs.len();
    if n < 2 {
        return c.clone();
    }
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let p = segs[i][0]; // the vertex (== segs[prev][3])
        let din = p - segs[prev][2]; // incoming tangent direction at p
        let dout = segs[i][1] - p; // outgoing tangent direction at p
        let (lin, lout) = (din.hypot(), dout.hypot());
        if lin < 1e-6 || lout < 1e-6 {
            continue;
        }
        let cos_turn = (din / lin).dot(dout / lout);
        if cos_turn < (keep_corner_deg.to_radians()).cos() {
            continue; // turns harder than the threshold — keep the corner
        }
        let t = din / lin + dout / lout;
        let tl = t.hypot();
        if tl < 1e-9 {
            continue; // exactly opposing tangents — leave it
        }
        let dir = t / tl;
        // Attenuate handle length as the turn sharpens: long handles
        // along the (unstable) averaged direction of a near-reversal
        // invert the outline into loops. cos(turn/2) is 1 for a
        // straight-through join and 0 at a full reversal, so tips
        // become small rounded caps and stay smooth.
        let scale = ((1.0 + cos_turn.clamp(-1.0, 1.0)) * 0.5).sqrt();
        segs[prev][2] = p - dir * (lin * scale);
        segs[i][1] = p + dir * (lout * scale);
    }

    // Rebuild as a UFO ring of smooth curve points; the closing segment's
    // handles precede point 0.
    rebuild_smooth_contour(&segs)
}

/// Rebuild a closed cubic ring as a UFO `Contour` where every on-curve point
/// is a smooth curve node.
fn rebuild_smooth_contour(segs: &[[Point; 4]]) -> Contour {
    let n = segs.len();
    let mut points: Vec<OutlinePoint> = Vec::with_capacity(n * 3);
    points.push(on(segs[0][0]));
    for (i, s) in segs.iter().enumerate() {
        points.push(off(s[1]));
        points.push(off(s[2]));
        if i < n - 1 {
            points.push(on(s[3]));
        }
    }
    Contour { points }
}

/// Parsimonious G2-continuous smooth contour fitting:
/// 1. Convert EVERY structural on-curve node to a smooth cubic join (G1,
///    zero exceptions) and clamp every handle inside its Magic Triangle.
/// 2. If the unblurred source raster is available, refit handle lengths
///    against the crisp 0.5-ink edge (recovering pre-blur erosion on
///    shoulders, brackets, and counters) without moving on-curve extrema.
/// 3. Relax handle lengths via Gauss-Seidel sweeps to match incoming and
///    outgoing curvature (`kappa_- == kappa_+`) at every non-inflection smooth
///    join, staying strictly inside Magic Triangle bounds.
fn smoothify_g2(
    c: &Contour,
    raster: Option<&RasterTarget>,
    scale: f64,
) -> Contour {
    let mut segs = cubic_segs(c);
    let n = segs.len();
    if n < 2 {
        return c.clone();
    }

    // 1. Align EVERY on-curve node to a smooth tangent (no exceptions).
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let p = segs[i][0];
        let din = p - segs[prev][2];
        let dout = segs[i][1] - p;
        let (lin, lout) = (din.hypot(), dout.hypot());
        if lin < 1e-6 || lout < 1e-6 {
            continue;
        }
        let u_in = din / lin;
        let u_out = dout / lout;
        let cos_turn = u_in.dot(u_out);
        let t = u_in + u_out;
        let tl = t.hypot();
        let (dir, atten) = if tl < 1e-9 {
            // Exact 180-deg reversal: form a tiny smooth rounded cap along the
            // perpendicular so the node stays strictly smooth without looping.
            (Vec2::new(-u_in.y, u_in.x), 0.12)
        } else {
            (
                t / tl,
                ((1.0 + cos_turn.clamp(-1.0, 1.0)) * 0.5).sqrt().max(0.12),
            )
        };
        segs[prev][2] = p - dir * (lin * atten);
        segs[i][1] = p + dir * (lout * atten);
    }

    // Extract fixed unit tangent directions for every segment end so all
    // subsequent passes preserve exact G1 collinearity and H/V extrema.
    let mut t0 = vec![Vec2::ZERO; n];
    let mut t1 = vec![Vec2::ZERO; n]; // points INTO seg[i][3]
    for i in 0..n {
        let d0 = segs[i][1] - segs[i][0];
        let d1 = segs[i][3] - segs[i][2];
        let chord = segs[i][3] - segs[i][0];
        let chord_dir = if chord.hypot() > 1e-9 {
            chord / chord.hypot()
        } else {
            Vec2::new(1.0, 0.0)
        };
        t0[i] = if d0.hypot() > 1e-9 {
            d0 / d0.hypot()
        } else {
            chord_dir
        };
        t1[i] = if d1.hypot() > 1e-9 {
            d1 / d1.hypot()
        } else {
            chord_dir
        };
    }

    // Compute per-segment Magic Triangle handle-length bounds `[min, max]`.
    let bounds: Vec<(f64, f64, f64, f64)> = (0..n)
        .map(|i| magic_triangle_bounds(segs[i][0], t0[i], segs[i][3], t1[i]))
        .collect();

    // Clamp initial handles strictly inside their Magic Triangle.
    for i in 0..n {
        let (min0, max0, min1, max1) = bounds[i];
        let h0 = (segs[i][1] - segs[i][0]).hypot().clamp(min0, max0);
        let h1 = (segs[i][3] - segs[i][2]).hypot().clamp(min1, max1);
        segs[i][1] = segs[i][0] + t0[i] * h0;
        segs[i][2] = segs[i][3] - t1[i] * h1;
    }

    // Determine which side of the contour holds ink in pixel space.
    let ink_left = raster.and_then(|rt| contour_ink_is_left(rt, &segs, scale));

    // 2. Pass 1: Unblurred-raster handle refit (2 sweeps of 1D golden-section
    //    per handle, locking tangents and Magic Triangle bounds).
    if let (Some(rt), Some(left)) = (raster, ink_left) {
        for _sweep in 0..2 {
            for i in 0..n {
                let (min0, max0, min1, max1) = bounds[i];
                let p0 = segs[i][0];
                let p3 = segs[i][3];
                let h0_cur = (segs[i][1] - p0).hypot().clamp(min0, max0);
                let h1_cur =
                    (segs[i][3] - segs[i][2]).hypot().clamp(min1, max1);
                let base_loss = segment_raster_loss(rt, &segs[i], scale, left);

                let h0 = golden_min(min0, max0, 12, |cand| {
                    let s = [p0, p0 + t0[i] * cand, p3 - t1[i] * h1_cur, p3];
                    segment_raster_loss(rt, &s, scale, left)
                });
                let h1 = golden_min(min1, max1, 12, |cand| {
                    let s = [p0, p0 + t0[i] * h0, p3 - t1[i] * cand, p3];
                    segment_raster_loss(rt, &s, scale, left)
                });
                let cand = [p0, p0 + t0[i] * h0, p3 - t1[i] * h1, p3];
                if segment_raster_loss(rt, &cand, scale, left) < base_loss {
                    segs[i][1] = cand[1];
                    segs[i][2] = cand[2];
                } else {
                    segs[i][1] = p0 + t0[i] * h0_cur;
                    segs[i][2] = p3 - t1[i] * h1_cur;
                }
            }
        }
    }

    // Record fixed per-segment baseline raster losses after Pass 1 so later
    // G2 sweeps can never compound drift across iterations.
    let baseline_loss: Vec<f64> =
        if let (Some(rt), Some(left)) = (raster, ink_left) {
            (0..n)
                .map(|i| segment_raster_loss(rt, &segs[i], scale, left))
                .collect()
        } else {
            vec![0.0; n]
        };

    // 3. Pass 2: Joint G2 curvature-continuity + unblurred-raster relaxation.
    //    At smooth vertex `i`, incoming curvature is `2/3 * d_in / h_in^2` and
    //    outgoing curvature is `2/3 * d_out / h_out^2`. When `d_in` and `d_out`
    //    share sign, `(h_in, h_out) = (a * sqrt(|d_in|), a * sqrt(|d_out|))`
    //    has EXACT G2 continuity (`kappa_in == kappa_out`) for every `a > 0`.
    let joint_sweeps = if raster.is_some() { 16 } else { 0 };
    for _sweep in 0..joint_sweeps {
        for i in 0..n {
            let prev = (i + n - 1) % n;
            let p = segs[i][0];
            let tan = t0[i];
            let d_in = cross2(tan, segs[prev][1] - p);
            let d_out = cross2(tan, segs[i][2] - p);
            if d_in * d_out <= 1e-4 {
                continue; // inflection or flat — do not force a sign flip
            }
            let s_in = d_in.abs().sqrt();
            let s_out = d_out.abs().sqrt();
            let (_, _, min_in, max_in) = bounds[prev];
            let (min_out, max_out, _, _) = bounds[i];
            let a_min = (min_in / s_in).max(min_out / s_out);
            let a_max = (max_in / s_in).min(max_out / s_out);
            if a_min >= a_max {
                continue;
            }
            let h_in_cur = (p - segs[prev][2]).hypot();
            let h_out_cur = (segs[i][1] - p).hypot();
            let a_cur = ((h_in_cur / s_in) * (h_out_cur / s_out))
                .sqrt()
                .clamp(a_min, a_max);

            let a_best = if let (Some(rt), Some(left)) = (raster, ink_left) {
                golden_min(a_min, a_max, 10, |a| {
                    let s_prev =
                        [segs[prev][0], segs[prev][1], p - tan * (a * s_in), p];
                    let s_next =
                        [p, p + tan * (a * s_out), segs[i][2], segs[i][3]];
                    // Small tether toward current scale prevents global drift.
                    let tether =
                        0.015 * ((a - a_cur) / a_cur.max(1e-3)).powi(2);
                    segment_raster_loss(rt, &s_prev, scale, left)
                        + segment_raster_loss(rt, &s_next, scale, left)
                        + tether
                })
            } else {
                a_cur
            };

            let omega = 0.7;
            let h_in_new = (h_in_cur * (1.0 - omega) + (a_best * s_in) * omega)
                .clamp(min_in, max_in);
            let h_out_new = (h_out_cur * (1.0 - omega)
                + (a_best * s_out) * omega)
                .clamp(min_out, max_out);
            let cand_prev =
                [segs[prev][0], segs[prev][1], p - tan * h_in_new, p];
            let cand_next = [p, p + tan * h_out_new, segs[i][2], segs[i][3]];
            if let (Some(rt), Some(left)) = (raster, ink_left) {
                let budget =
                    (baseline_loss[prev] + baseline_loss[i]) * 1.25 + 0.025;
                let new_loss = segment_raster_loss(rt, &cand_prev, scale, left)
                    + segment_raster_loss(rt, &cand_next, scale, left);
                if new_loss > budget {
                    continue;
                }
            }
            segs[prev][2] = cand_prev[2];
            segs[i][1] = cand_next[1];
        }
    }

    // 4. Pass 3: Final exact-G2 polish (area-preserving Gauss-Seidel sweeps
    //    inside Magic Triangle bounds, guarded against fixed baseline drift).
    for _sweep in 0..16 {
        for i in 0..n {
            let prev = (i + n - 1) % n;
            let p = segs[i][0];
            let tan = t0[i];
            let d_in = cross2(tan, segs[prev][1] - p);
            let d_out = cross2(tan, segs[i][2] - p);
            if d_in * d_out <= 1e-4 {
                continue;
            }
            let s_in = d_in.abs().sqrt();
            let s_out = d_out.abs().sqrt();
            let (_, _, min_in, max_in) = bounds[prev];
            let (min_out, max_out, _, _) = bounds[i];
            let a_min = (min_in / s_in).max(min_out / s_out);
            let a_max = (max_in / s_in).min(max_out / s_out);
            if a_min >= a_max {
                continue;
            }
            let h_in_cur = (p - segs[prev][2]).hypot();
            let h_out_cur = (segs[i][1] - p).hypot();
            let a_target = ((h_in_cur / s_in) * (h_out_cur / s_out))
                .sqrt()
                .clamp(a_min, a_max);
            let omega = 0.75;
            let h_in_new = (h_in_cur * (1.0 - omega)
                + (a_target * s_in) * omega)
                .clamp(min_in, max_in);
            let h_out_new = (h_out_cur * (1.0 - omega)
                + (a_target * s_out) * omega)
                .clamp(min_out, max_out);
            let cand_prev =
                [segs[prev][0], segs[prev][1], p - tan * h_in_new, p];
            let cand_next = [p, p + tan * h_out_new, segs[i][2], segs[i][3]];
            if let (Some(rt), Some(left)) = (raster, ink_left) {
                let budget =
                    (baseline_loss[prev] + baseline_loss[i]) * 1.25 + 0.020;
                let new_loss = segment_raster_loss(rt, &cand_prev, scale, left)
                    + segment_raster_loss(rt, &cand_next, scale, left);
                if new_loss > budget {
                    continue;
                }
            }
            segs[prev][2] = cand_prev[2];
            segs[i][1] = cand_next[1];
        }
    }

    rebuild_smooth_contour(&segs)
}

fn cross2(a: Vec2, b: Vec2) -> f64 {
    a.x * b.y - a.y * b.x
}

/// Magic Triangle handle-length bounds `(min0, max0, min1, max1)` for a cubic
/// segment from `p0` (leaving along unit `t0`) to `p3` (arriving along unit
/// `t1`). Keeps handles strictly inside the tangent intersection triangle so
/// curves never self-intersect or overshoot their bounding wedge.
fn magic_triangle_bounds(
    p0: Point,
    t0: Vec2,
    p3: Point,
    t1: Vec2,
) -> (f64, f64, f64, f64) {
    let chord = (p3 - p0).hypot();
    if chord < 1e-6 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let min_h = (chord * 0.04).max(1e-3);
    let r = p3 - p0;
    let chord_dir = r / chord;
    // Project tangents onto chord direction: only clamp handles that point
    // strictly backward (`dot < -0.15`), preserving 180-deg semicircular arches
    // where `dot == 0`.
    let dot0 = t0.dot(chord_dir);
    let dot1 = t1.dot(chord_dir);
    let fallback0 = if dot0 < -0.15 {
        chord * 0.18
    } else {
        chord * 0.65
    };
    let fallback1 = if dot1 < -0.15 {
        chord * 0.18
    } else {
        chord * 0.65
    };
    // Ray intersection: p0 + s * t0 = p3 - u * t1  =>  s * t0 + u * t1 = p3 - p0
    let det = cross2(t0, t1);
    let (mut max0, mut max1) = if det.abs() > 1e-6 {
        let s = cross2(r, t1) / det;
        let u = cross2(t0, r) / det;
        if s > 0.0 && u > 0.0 {
            let cap = chord * 0.85;
            ((s * 0.90).min(cap), (u * 0.90).min(cap))
        } else {
            (fallback0, fallback1)
        }
    } else {
        (fallback0, fallback1)
    };
    if dot0 < -0.15 {
        max0 = max0.min(chord * 0.18);
    }
    if dot1 < -0.15 {
        max1 = max1.min(chord * 0.18);
    }
    max0 = max0.max(min_h);
    max1 = max1.max(min_h);
    (min_h, max0, min_h, max1)
}

fn cubic_eval(seg: &[Point; 4], t: f64) -> (Point, Vec2) {
    let mt = 1.0 - t;
    let b0 = mt * mt * mt;
    let b1 = 3.0 * mt * mt * t;
    let b2 = 3.0 * mt * t * t;
    let b3 = t * t * t;
    let pt = Point::new(
        b0 * seg[0].x + b1 * seg[1].x + b2 * seg[2].x + b3 * seg[3].x,
        b0 * seg[0].y + b1 * seg[1].y + b2 * seg[2].y + b3 * seg[3].y,
    );
    let d = (seg[1] - seg[0]) * (3.0 * mt * mt)
        + (seg[2] - seg[1]) * (6.0 * mt * t)
        + (seg[3] - seg[2]) * (3.0 * t * t);
    (pt, d)
}

fn contour_ink_is_left(
    rt: &RasterTarget,
    segs: &[[Point; 4]],
    scale: f64,
) -> Option<bool> {
    let inv = 1.0 / scale.max(1e-6);
    let mut left = 0.0;
    let mut right = 0.0;
    for seg in segs {
        for k in 1..4 {
            let (p, d) = cubic_eval(seg, k as f64 * 0.25);
            let dl = d.hypot();
            if dl < 1e-9 {
                continue;
            }
            let nrm = Vec2::new(-d.y / dl, d.x / dl);
            let px = p.x * inv;
            let py = p.y * inv;
            for off in [0.75, 1.5] {
                left += rt.coverage(px + nrm.x * off, py + nrm.y * off);
                right += rt.coverage(px - nrm.x * off, py - nrm.y * off);
            }
        }
    }
    if (left - right).abs() < 1e-6 {
        None
    } else {
        Some(left > right)
    }
}

/// Unblurred raster edge-alignment loss for one cubic segment in em space.
fn segment_raster_loss(
    rt: &RasterTarget,
    seg: &[Point; 4],
    scale: f64,
    ink_left: bool,
) -> f64 {
    let inv = 1.0 / scale.max(1e-6);
    let sign = if ink_left { 1.0 } else { -1.0 };
    const SAMPLES: usize = 11;
    let mut total = 0.0;
    for k in 1..=SAMPLES {
        let t = k as f64 / (SAMPLES + 1) as f64;
        let (p, d) = cubic_eval(seg, t);
        let px = p.x * inv;
        let py = p.y * inv;
        let c0 = rt.coverage(px, py);
        let e0 = c0 - 0.5;
        let mut loss = e0 * e0;
        let dl = d.hypot();
        if dl > 1e-9 {
            let nx = (-d.y / dl) * sign;
            let ny = (d.x / dl) * sign;
            for &(off, w) in &[(0.75, 0.25), (2.25, 0.15)] {
                let c_in = rt.coverage(px + nx * off, py + ny * off);
                let c_out = rt.coverage(px - nx * off, py - ny * off);
                loss += w * (c_in - 1.0).powi(2) + w * c_out.powi(2);
            }
        }
        total += loss;
    }
    total / SAMPLES as f64
}

fn golden_min(
    mut lo: f64,
    mut hi: f64,
    iters: usize,
    mut f: impl FnMut(f64) -> f64,
) -> f64 {
    if hi - lo <= 1e-9 {
        return 0.5 * (lo + hi);
    }
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let mut x1 = hi - (hi - lo) * INV_PHI;
    let mut x2 = lo + (hi - lo) * INV_PHI;
    let mut f1 = f(x1);
    let mut f2 = f(x2);
    for _ in 0..iters {
        if f1 < f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - (hi - lo) * INV_PHI;
            f1 = f(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + (hi - lo) * INV_PHI;
            f2 = f(x2);
        }
    }
    if f1 < f2 { x1 } else { x2 }
}

/// Flatten the contour's curves to straight line segments at `LINE_TOL`,
/// producing an all-line polygon with no off-curve points.
fn linify(c: &Contour) -> Contour {
    let bez = Outline {
        contours: vec![c.clone()],
    }
    .to_bezpaths()
    .pop()
    .unwrap_or_default();

    let mut verts: Vec<Point> = Vec::new();
    kurbo::flatten(bez.elements().iter().copied(), LINE_TOL, |el| match el {
        PathEl::MoveTo(p) | PathEl::LineTo(p) => verts.push(p),
        _ => {}
    });
    // Drop a closing point coincident with the start (the ring is implicit).
    let closes = verts.len() > 1
        && matches!((verts.first(), verts.last()),
            (Some(f), Some(l)) if (*f - *l).hypot() < 1e-6);
    if closes {
        verts.pop();
    }
    let points = verts
        .into_iter()
        .map(|p| OutlinePoint {
            x: p.x,
            y: p.y,
            kind: PointKind::Line,
            smooth: false,
        })
        .collect();
    Contour { points }
}

fn on(p: Point) -> OutlinePoint {
    OutlinePoint {
        x: p.x,
        y: p.y,
        kind: PointKind::Curve,
        smooth: true,
    }
}

fn off(p: Point) -> OutlinePoint {
    OutlinePoint {
        x: p.x,
        y: p.y,
        kind: PointKind::OffCurve,
        smooth: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurbo::BezPath;

    fn square() -> Outline {
        let mut p = BezPath::new();
        p.move_to((0.0, 0.0));
        p.line_to((100.0, 0.0));
        p.line_to((100.0, 100.0));
        p.line_to((0.0, 100.0));
        p.close_path();
        Outline::from_bezpaths(&[p])
    }

    #[test]
    fn smooth_makes_every_point_a_smooth_curve() {
        let out = apply(square(), TraceMode::Smooth, 180.0);
        let pts = &out.contours[0].points;
        // every on-curve point is a smooth curve point; the rest are off-curve.
        for p in pts {
            match p.kind {
                PointKind::Curve => {
                    assert!(p.smooth, "on-curve must be smooth")
                }
                PointKind::OffCurve => {}
                k => panic!("unexpected kind {k:?}"),
            }
        }
        // 4 corners -> 4 smooth on-curve points, each with 2 handles = 12.
        let on = pts.iter().filter(|p| p.kind == PointKind::Curve).count();
        assert_eq!(on, 4);
        assert_eq!(pts.len(), 12);
    }

    #[test]
    fn line_only_has_no_off_curve_points() {
        // A circle-ish outline so there are real curves to flatten.
        let mut p = BezPath::new();
        p.move_to((50.0, 0.0));
        p.curve_to((78.0, 0.0), (100.0, 22.0), (100.0, 50.0));
        p.curve_to((100.0, 78.0), (78.0, 100.0), (50.0, 100.0));
        p.curve_to((22.0, 100.0), (0.0, 78.0), (0.0, 50.0));
        p.curve_to((0.0, 22.0), (22.0, 0.0), (50.0, 0.0));
        p.close_path();
        let out =
            apply(Outline::from_bezpaths(&[p]), TraceMode::LineOnly, 180.0);
        let pts = &out.contours[0].points;
        assert!(pts.iter().all(|p| p.kind == PointKind::Line));
        // a flattened quarter-circle yields several segments, not 4.
        assert!(pts.len() > 8, "got {} line points", pts.len());
    }

    #[test]
    fn default_is_unchanged() {
        let sq = square();
        assert_eq!(apply(sq.clone(), TraceMode::Default, 180.0), sq);
    }
}
