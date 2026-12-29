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
    apply_with_raster(outline, mode, keep_corner_deg, None, 1.0, 0.0, 0.0)
}

/// Apply the output-shape constraint of `mode` to `outline`, optionally using
/// the unblurred source raster (at `scale` em-units per pixel) and dyadic grid
/// settings to refit handles in `SmoothG2` mode while optimizing curvature
/// continuity.
pub(crate) fn apply_with_raster(
    outline: Outline,
    mode: TraceMode,
    keep_corner_deg: f64,
    raster: Option<&RasterTarget>,
    scale: f64,
    grid: f64,
    structure_grid: f64,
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
                .map(|c| smoothify_g2(c, raster, scale, grid, structure_grid))
                .collect(),
        },
        TraceMode::LineOnly => Outline {
            contours: outline.contours.iter().map(linify).collect(),
        },
    }
}

/// The contour's segments as cubics (lines and quadratics raised), plus a
/// flag marking genuine long axis-aligned (H/V) `LineTo` segments that
/// `SmoothG2` may preserve with smooth curve-to-line joins.
fn cubic_segs_with_hv_lines(c: &Contour) -> (Vec<[Point; 4]>, Vec<bool>) {
    let bez = Outline {
        contours: vec![c.clone()],
    }
    .to_bezpaths()
    .pop()
    .unwrap_or_default();
    let mut segs = Vec::new();
    let mut is_hv_line = Vec::new();
    for seg in bez.segments() {
        let (cb, hv_line) = match seg {
            PathSeg::Cubic(c) => (c, false),
            PathSeg::Quad(q) => (q.raise(), false),
            PathSeg::Line(l) => {
                let d = l.p1 - l.p0;
                let len = d.hypot();
                let axis_aligned =
                    (d.x.abs() < 1e-3 || d.y.abs() < 1e-3) && len >= 18.0;
                (
                    CubicBez::new(
                        l.p0,
                        l.p0.lerp(l.p1, 1.0 / 3.0),
                        l.p0.lerp(l.p1, 2.0 / 3.0),
                        l.p1,
                    ),
                    axis_aligned,
                )
            }
        };
        segs.push([cb.p0, cb.p1, cb.p2, cb.p3]);
        is_hv_line.push(hv_line);
    }
    (segs, is_hv_line)
}

/// The contour's segments as cubics (lines and quadratics raised).
fn cubic_segs(c: &Contour) -> Vec<[Point; 4]> {
    cubic_segs_with_hv_lines(c).0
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

/// Rebuild a closed ring as a UFO `Contour` where every on-curve point is
/// strictly smooth (`smooth: true`), preserving genuine H/V `LineTo` segments
/// where `is_hv_line[i]` is true.
fn rebuild_smooth_contour_with_lines(
    segs: &[[Point; 4]],
    is_hv_line: &[bool],
) -> Contour {
    let n = segs.len();
    let mut points: Vec<OutlinePoint> = Vec::with_capacity(n * 3);
    // Point 0 is the endpoint of the closing segment `segs[n - 1]`.
    let start_kind = if is_hv_line[n - 1] {
        PointKind::Line
    } else {
        PointKind::Curve
    };
    points.push(OutlinePoint {
        x: segs[0][0].x,
        y: segs[0][0].y,
        kind: start_kind,
        smooth: true,
    });
    for (i, s) in segs.iter().enumerate() {
        if !is_hv_line[i] {
            points.push(off(s[1]));
            points.push(off(s[2]));
        }
        if i < n - 1 {
            points.push(OutlinePoint {
                x: s[3].x,
                y: s[3].y,
                kind: if is_hv_line[i] {
                    PointKind::Line
                } else {
                    PointKind::Curve
                },
                smooth: true,
            });
        }
    }
    Contour { points }
}

/// Parsimonious G2-continuous smooth contour fitting:
/// 1. Replace tiny degenerate decorative eyelets with a clean 4-extremum oval.
/// 2. At sharp turns (`> 22°`), fillet the corner into two smooth nodes using
///    exact de Casteljau subdivision so straight walls stay on-axis and sharp
///    feet/beaks/counters never get amputated by 45° tangent averaging, while
///    preserving genuine long H/V `LineTo` segments with smooth curve exits.
/// 3. Clamp every handle inside its Magic Triangle.
/// 4. Refit handle lengths against the unblurred source raster, balance
///    opposite handles for G2 continuity guarded against fixed baseline drift,
///    and optionally snap to the optical-budget dyadic 8/2 grid.
fn smoothify_g2(
    c: &Contour,
    raster: Option<&RasterTarget>,
    scale: f64,
    grid: f64,
    structure_grid: f64,
) -> Contour {
    let (raw_segs, raw_hv_lines) = cubic_segs_with_hv_lines(c);
    if raw_segs.len() < 2 {
        return c.clone();
    }

    // 0. Tiny decorative eyelets (e.g. small <= 75 em-unit holes) often collapse
    //    into crumpled 2–5 node blobs when traced and smoothed. Fit a clean
    //    4-extremum smooth oval preserving winding and bounding box.
    if let Some(oval) = try_clean_tiny_eyelet(&raw_segs) {
        return oval;
    }

    // 1. Fillet sharp turns (> 22°) into two smooth nodes stepped slightly back
    //    along each leg via exact de Casteljau subdivision, preserving wall
    //    tangents and keeping every single on-curve point strictly smooth.
    let (mut segs, is_hv_line) =
        fillet_sharp_corners(&raw_segs, &raw_hv_lines, raster, scale);
    let n = segs.len();
    if n < 2 {
        return c.clone();
    }

    // Gently align any remaining un-filleted tangent mismatches so every
    // on-curve vertex is strictly G1-smooth with zero exceptions. When one
    // side is a preserved H/V LineTo, lock the tangent to the line axis.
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
        if cos_turn > 0.999_99 {
            continue; // already exact G1 (e.g. from de Casteljau fillet)
        }
        if is_hv_line[prev] && !is_hv_line[i] {
            let att_out =
                ((1.0 + cos_turn.clamp(-1.0, 1.0)) * 0.5).sqrt().max(0.2);
            segs[i][1] = p + u_in * (lout * att_out);
            continue;
        }
        if is_hv_line[i] && !is_hv_line[prev] {
            let att_in =
                ((1.0 + cos_turn.clamp(-1.0, 1.0)) * 0.5).sqrt().max(0.2);
            segs[prev][2] = p - u_out * (lin * att_in);
            continue;
        }
        if is_hv_line[prev] && is_hv_line[i] {
            continue;
        }
        let w_in = (segs[prev][3] - segs[prev][0]).hypot().max(1.0);
        let w_out = (segs[i][3] - segs[i][0]).hypot().max(1.0);
        let t = u_in * w_in + u_out * w_out;
        let tl = t.hypot();
        let (dir, atten) = if tl < 1e-9 {
            (Vec2::new(-u_in.y, u_in.x), 0.12)
        } else {
            let dir = t / tl;
            let c_in = u_in.dot(dir).clamp(-1.0, 1.0);
            let c_out = u_out.dot(dir).clamp(-1.0, 1.0);
            let att_in = ((1.0 + c_in) * 0.5).sqrt().max(0.15);
            let att_out = ((1.0 + c_out) * 0.5).sqrt().max(0.15);
            segs[prev][2] = p - dir * (lin * att_in);
            segs[i][1] = p + dir * (lout * att_out);
            continue;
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
    let mut bounds: Vec<(f64, f64, f64, f64)> = (0..n)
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
    //    per handle, locking tangents, Magic Triangle bounds, and H/V lines).
    if let (Some(rt), Some(left)) = (raster, ink_left) {
        for _sweep in 0..2 {
            for i in 0..n {
                if is_hv_line[i] {
                    continue;
                }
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

    // 2b. Snap on-curve points to the optical-budget dyadic 8/4/2 grid BEFORE
    //     G2 relaxation so the G2 solver balances handles on the final snapped
    //     on-curve positions (and straight H/V stems stay strictly on-axis).
    if grid > 0.0 {
        snap_smooth_g2_on_curve(
            &mut segs,
            &is_hv_line,
            grid,
            structure_grid,
            raster,
            ink_left,
            scale,
        );
        for i in 0..n {
            bounds[i] =
                magic_triangle_bounds(segs[i][0], t0[i], segs[i][3], t1[i]);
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
            if is_hv_line[prev] || is_hv_line[i] {
                continue;
            }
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
                    (baseline_loss[prev] + baseline_loss[i]) * 1.35 + 0.030;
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
            if is_hv_line[prev] || is_hv_line[i] {
                continue;
            }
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
                    (baseline_loss[prev] + baseline_loss[i]) * 1.35 + 0.025;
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

    // 5. Snap off-curve handles onto the dyadic grid (preferring 8-grid on H/V
    //    handles only when it preserves G2 continuity and Magic Triangle
    //    containment; otherwise snapping cleanly to the 2-unit fine grid).
    if grid > 0.0 {
        snap_smooth_g2_handles(
            &mut segs,
            &is_hv_line,
            &bounds,
            grid,
            structure_grid,
        );
    }

    rebuild_smooth_contour_with_lines(&segs, &is_hv_line)
}

/// Snap on-curve points to the optical-budget dyadic 8/4/2 grid, carrying
/// attached handles by the same delta and keeping H/V line axes aligned.
fn snap_smooth_g2_on_curve(
    segs: &mut [[Point; 4]],
    is_hv_line: &[bool],
    grid: f64,
    structure_grid: f64,
    raster: Option<&RasterTarget>,
    ink_left: Option<bool>,
    scale: f64,
) {
    let n = segs.len();
    let quant = |v: f64, step: f64| (v / step).round() * step;
    let pick_coord = |v: f64| -> f64 {
        if structure_grid > grid {
            let c8 = quant(v, structure_grid);
            if (c8 - v).abs() <= structure_grid * 0.42 {
                return c8;
            }
            let half = structure_grid * 0.5;
            if half > grid {
                let c4 = quant(v, half);
                if (c4 - v).abs() <= grid {
                    return c4;
                }
            }
        }
        quant(v, grid)
    };

    // Snap on-curve vertices, carrying their attached handles by the same delta.
    let mut new_on: Vec<Point> = (0..n)
        .map(|i| {
            let p = segs[i][0];
            Point::new(pick_coord(p.x), pick_coord(p.y))
        })
        .collect();

    // Keep preserved H/V line endpoints aligned on their shared axis.
    for i in 0..n {
        if !is_hv_line[i] {
            continue;
        }
        let j = (i + 1) % n;
        let orig_d = segs[i][3] - segs[i][0];
        if orig_d.x.abs() < 1e-3 {
            let sx = pick_coord(0.5 * (segs[i][0].x + segs[i][3].x));
            new_on[i].x = sx;
            new_on[j].x = sx;
        } else if orig_d.y.abs() < 1e-3 {
            let sy = pick_coord(0.5 * (segs[i][0].y + segs[i][3].y));
            new_on[i].y = sy;
            new_on[j].y = sy;
        }
    }

    // Apply on-curve deltas (checking optical raster budget for coarse 8-snaps;
    // fall back to `grid` if an 8-snap would noticeably hurt raster fit).
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let old_p = segs[i][0];
        let mut target = new_on[i];
        if let (Some(rt), Some(left)) = (raster, ink_left)
            && !is_hv_line[prev]
            && !is_hv_line[i]
        {
            let d = target - old_p;
            if d.hypot() > grid {
                let cand_prev =
                    [segs[prev][0], segs[prev][1], segs[prev][2] + d, target];
                let cand_next =
                    [target, segs[i][1] + d, segs[i][2], segs[i][3]];
                let old_loss =
                    segment_raster_loss(rt, &segs[prev], scale, left)
                        + segment_raster_loss(rt, &segs[i], scale, left);
                let new_loss = segment_raster_loss(rt, &cand_prev, scale, left)
                    + segment_raster_loss(rt, &cand_next, scale, left);
                if new_loss > old_loss * 1.25 + 0.035 {
                    target =
                        Point::new(quant(old_p.x, grid), quant(old_p.y, grid));
                }
            }
        }
        let delta = target - old_p;
        segs[prev][3] = target;
        segs[prev][2] += delta;
        segs[i][0] = target;
        segs[i][1] += delta;
    }
}

/// Relative curvature jump at smooth vertex `i` (`0.0` = exact G2).
fn vertex_rel_kappa_jump(segs: &[[Point; 4]], i: usize) -> f64 {
    let n = segs.len();
    let prev = (i + n - 1) % n;
    let p = segs[i][0];
    let din = p - segs[prev][2];
    let dout = segs[i][1] - p;
    let (hin, hout) = (din.hypot(), dout.hypot());
    if hin < 1e-4 || hout < 1e-4 {
        return 2.0;
    }
    let tan = dout / hout;
    let k_in = (2.0 / 3.0) * cross2(tan, segs[prev][1] - p) / (hin * hin);
    let k_out = (2.0 / 3.0) * cross2(tan, segs[i][2] - p) / (hout * hout);
    let denom = k_in.abs().max(k_out.abs());
    if denom < 1e-7 {
        0.0
    } else {
        (k_in - k_out).abs() / denom
    }
}

/// Snap off-curve handles onto the dyadic grid while preserving H/V locks,
/// Magic Triangle bounds, collinearity, and green G2 continuity (preferring
/// 8-grid on H/V handles whenever it stays G2-green, otherwise picking the
/// 2-grid multiple that minimizes curvature jump).
fn snap_smooth_g2_handles(
    segs: &mut [[Point; 4]],
    is_hv_line: &[bool],
    bounds: &[(f64, f64, f64, f64)],
    grid: f64,
    structure_grid: f64,
) {
    let n = segs.len();
    let quant = |v: f64, step: f64| (v / step).round() * step;

    // First snap H/V handles to the best 8-grid or 2-grid coordinate.
    for i in 0..n {
        if is_hv_line[i] {
            segs[i][1] = segs[i][0].lerp(segs[i][3], 1.0 / 3.0);
            segs[i][2] = segs[i][0].lerp(segs[i][3], 2.0 / 3.0);
            continue;
        }
        let (min0, max0, min1, max1) = bounds[i];
        for end in 0..2 {
            let (anchor, h_idx, vtx_idx, min_h, max_h) = if end == 0 {
                (segs[i][0], 1usize, i, min0, max0)
            } else {
                (segs[i][3], 2usize, (i + 1) % n, min1, max1)
            };
            let h = segs[i][h_idx];
            let dv = h - anchor;
            let is_vert = dv.x.abs() < 1e-2;
            let is_horiz = dv.y.abs() < 1e-2;
            if is_vert || is_horiz {
                let raw = if is_vert { h.y } else { h.x };
                let a_val = if is_vert { anchor.y } else { anchor.x };
                let sign = if is_vert { dv.y } else { dv.x };
                let v2 = quant(raw, grid);
                let mut cands = [v2, v2 - grid, v2 + grid, v2];
                let mut n_cands = 3;
                if structure_grid > grid {
                    let v8 = quant(raw, structure_grid);
                    if (v8 - raw).abs() <= 4.0 {
                        cands[3] = v8;
                        n_cands = 4;
                    }
                }
                let mut best_pt = if is_vert {
                    Point::new(anchor.x, v2)
                } else {
                    Point::new(v2, anchor.y)
                };
                let mut best_score = f64::INFINITY;
                for &val in &cands[..n_cands] {
                    let len = (val - a_val).abs();
                    if (val - a_val) * sign <= 0.0 || len < min_h || len > max_h
                    {
                        continue;
                    }
                    let pt = if is_vert {
                        Point::new(anchor.x, val)
                    } else {
                        Point::new(val, anchor.y)
                    };
                    segs[i][h_idx] = pt;
                    let jump = vertex_rel_kappa_jump(segs, vtx_idx);
                    // Prefer 8-grid on near-ties (bonus 0.03) and stay close
                    // to the continuous optimum.
                    let on_8 = structure_grid > grid
                        && (val - quant(val, structure_grid)).abs() < 1e-6;
                    let dist_pen = 0.005 * (val - raw).abs() / grid;
                    let score = jump + dist_pen - if on_8 { 0.03 } else { 0.0 };
                    if score < best_score {
                        best_score = score;
                        best_pt = pt;
                    }
                }
                segs[i][h_idx] = best_pt;
            } else {
                // Diagonal handle: snap to 2-grid (collinearity refined below).
                segs[i][h_idx] = Point::new(quant(h.x, grid), quant(h.y, grid));
            }
        }
    }

    // Refine diagonal smooth vertices so opposite handles share a clean
    // collinear direction on the 2-grid (<= 0.8 deg error).
    for i in 0..n {
        let prev = (i + n - 1) % n;
        if is_hv_line[prev] || is_hv_line[i] {
            continue;
        }
        let p = segs[i][0];
        let din = p - segs[prev][2];
        let dout = segs[i][1] - p;
        if din.x.abs() < 1e-2 || din.y.abs() < 1e-2 {
            continue; // already H/V
        }
        let (lin, lout) = (din.hypot(), dout.hypot());
        if lin < grid || lout < grid {
            continue;
        }
        // Keep the longer handle's exact grid direction and project the
        // shorter handle onto the nearest 2-grid point along that ray.
        let (long_v, short_is_out) = if lin >= lout {
            (din, true)
        } else {
            (dout, false)
        };
        let u = long_v / long_v.hypot();
        let target_len = if short_is_out { lout } else { lin };
        let ideal = if short_is_out {
            p + u * target_len
        } else {
            p - u * target_len
        };
        let bx = quant(ideal.x, grid);
        let by = quant(ideal.y, grid);
        let mut best_pt = Point::new(bx, by);
        let mut best_err = f64::INFINITY;
        for dx in [-grid, 0.0, grid] {
            for dy in [-grid, 0.0, grid] {
                let cand = Point::new(bx + dx, by + dy);
                let v = if short_is_out { cand - p } else { p - cand };
                let vl = v.hypot();
                if vl < grid * 0.5 {
                    continue;
                }
                let cross_sin = (u.x * v.y - u.y * v.x).abs() / vl;
                let len_err = (vl - target_len).abs() / target_len.max(1.0);
                let err = cross_sin * 10.0 + len_err * 0.5;
                if err < best_err {
                    best_err = err;
                    best_pt = cand;
                }
            }
        }
        if short_is_out {
            segs[i][1] = best_pt;
        } else {
            segs[prev][2] = best_pt;
        }
    }
}

fn cross2(a: Vec2, b: Vec2) -> f64 {
    a.x * b.y - a.y * b.x
}

/// Replace tiny closed eyelet contours (bbox max dimension <= 75 em units)
/// with a clean 4-extremum smooth ellipse preserving winding direction.
fn try_clean_tiny_eyelet(segs: &[[Point; 4]]) -> Option<Contour> {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut poly: Vec<Point> = Vec::with_capacity(segs.len() * 8);
    for seg in segs {
        for k in 0..8 {
            let (p, _) = cubic_eval(seg, k as f64 / 8.0);
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
            poly.push(p);
        }
    }
    let w = max_x - min_x;
    let h = max_y - min_y;
    if w.max(h) > 75.0 || w.min(h) < 1.0 {
        return None;
    }
    // Check circularity/compactness: only replace compact tiny eyelets, not
    // thin decorative strokes.
    let mut area2 = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        area2 += a.x * b.y - b.x * a.y;
    }
    let area = 0.5 * area2.abs();
    if area < 0.35 * w * h {
        return None;
    }
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let rx = 0.5 * w;
    let ry = 0.5 * h;
    const KAPPA: f64 = 0.552_284_749_8;
    let kx = rx * KAPPA;
    let ky = ry * KAPPA;
    let bot = Point::new(cx, min_y);
    let right = Point::new(max_x, cy);
    let top = Point::new(cx, max_y);
    let left = Point::new(min_x, cy);
    // Preserve winding sign (area2 > 0 is CCW, area2 < 0 is CW).
    let oval_segs = if area2 >= 0.0 {
        [
            [
                bot,
                Point::new(cx + kx, min_y),
                Point::new(max_x, cy - ky),
                right,
            ],
            [
                right,
                Point::new(max_x, cy + ky),
                Point::new(cx + kx, max_y),
                top,
            ],
            [
                top,
                Point::new(cx - kx, max_y),
                Point::new(min_x, cy + ky),
                left,
            ],
            [
                left,
                Point::new(min_x, cy - ky),
                Point::new(cx - kx, min_y),
                bot,
            ],
        ]
    } else {
        [
            [
                bot,
                Point::new(cx - kx, min_y),
                Point::new(min_x, cy - ky),
                left,
            ],
            [
                left,
                Point::new(min_x, cy + ky),
                Point::new(cx - kx, max_y),
                top,
            ],
            [
                top,
                Point::new(cx + kx, max_y),
                Point::new(max_x, cy + ky),
                right,
            ],
            [
                right,
                Point::new(max_x, cy - ky),
                Point::new(cx + kx, min_y),
                bot,
            ],
        ]
    };
    Some(rebuild_smooth_contour(&oval_segs))
}

/// Exact de Casteljau subdivision of cubic `seg` at parameter `t`.
fn split_cubic(seg: &[Point; 4], t: f64) -> ([Point; 4], [Point; 4]) {
    let q0 = seg[0].lerp(seg[1], t);
    let q1 = seg[1].lerp(seg[2], t);
    let q2 = seg[2].lerp(seg[3], t);
    let r0 = q0.lerp(q1, t);
    let r1 = q1.lerp(q2, t);
    let s = r0.lerp(r1, t);
    ([seg[0], q0, r0, s], [s, r1, q2, seg[3]])
}

/// Extract sub-cubic over parameter interval `[t0, t1]` (`0 <= t0 < t1 <= 1`).
fn sub_cubic(seg: &[Point; 4], t0: f64, t1: f64) -> [Point; 4] {
    let mut cur = *seg;
    let mut end_u = t1;
    if t0 > 1e-6 {
        let (_, right) = split_cubic(&cur, t0);
        cur = right;
        end_u = ((t1 - t0) / (1.0 - t0)).clamp(1e-4, 1.0);
    }
    if end_u < 1.0 - 1e-6 {
        let (left, _) = split_cubic(&cur, end_u);
        cur = left;
    }
    cur
}

/// Estimate arc length of a cubic segment via 8-step chord sum.
fn cubic_arc_len(seg: &[Point; 4]) -> f64 {
    let mut prev = seg[0];
    let mut sum = 0.0;
    for k in 1..=8 {
        let (p, _) = cubic_eval(seg, k as f64 / 8.0);
        sum += (p - prev).hypot();
        prev = p;
    }
    sum
}

/// Build the smooth circular-arc fillet cubic connecting `p_a` (leaving along
/// unit `u_a`) to `p_b` (arriving along unit `u_b`) around original corner `p`.
fn build_fillet_cubic(
    p_a: Point,
    u_a: Vec2,
    p_b: Point,
    u_b: Vec2,
    corner: Point,
) -> [Point; 4] {
    let chord = (p_b - p_a).hypot().max(1e-6);
    let cos_turn = u_a.dot(u_b).clamp(-1.0, 1.0);
    let half_cos = ((1.0 + cos_turn) * 0.5).sqrt();
    // Exact circular-arc Bezier handle fraction of tangent-to-apex distance:
    // 4/3 * cos(theta/2) / (1 + cos(theta/2)) == 0.5523 at 90 degrees.
    let arc_k = (4.0 / 3.0) * half_cos / (1.0 + half_cos).max(1e-6);

    let r = p_b - p_a;
    let det = cross2(u_a, u_b);
    let s_apx = (corner - p_a).dot(u_a).max(chord * 0.25);
    let u_apx = (p_b - corner).dot(u_b).max(chord * 0.25);
    let (s, u) = if det.abs() > 1e-6 {
        let s_ray = cross2(r, u_b) / det;
        let u_ray = cross2(u_a, r) / det;
        if s_ray > 0.0
            && u_ray > 0.0
            && s_ray < chord * 2.5
            && u_ray < chord * 2.5
        {
            (s_ray, u_ray)
        } else {
            (s_apx, u_apx)
        }
    } else {
        (s_apx, u_apx)
    };
    let h_a = (s * arc_k)
        .clamp(chord * 0.14, (s * 0.88).min(chord * 0.72).max(chord * 0.14));
    let h_b = (u * arc_k)
        .clamp(chord * 0.14, (u * 0.88).min(chord * 0.72).max(chord * 0.14));
    [p_a, p_a + u_a * h_a, p_b - u_b * h_b, p_b]
}

/// Replace sharp turns (`> 22°`) with tight 2-node smooth circular-arc fillets
/// via de Casteljau subdivision so incoming and outgoing wall tangents stay
/// exact and feet/beaks/counter corners never get tilted or amputated.
/// Preserves genuine long H/V `LineTo` segments with smooth tangent exits.
fn fillet_sharp_corners(
    segs: &[[Point; 4]],
    raw_hv_lines: &[bool],
    raster: Option<&RasterTarget>,
    scale: f64,
) -> (Vec<[Point; 4]>, Vec<bool>) {
    let n = segs.len();
    let cos_fillet = 22.0_f64.to_radians().cos();
    let arc_lens: Vec<f64> = segs.iter().map(cubic_arc_len).collect();
    let ink_left = raster.and_then(|rt| contour_ink_is_left(rt, segs, scale));

    // Decide per-vertex fillet setback fraction along incoming & outgoing legs.
    let mut t_end = vec![0.0_f64; n]; // trim from end of seg[prev]
    let mut t_start = vec![0.0_f64; n]; // trim from start of seg[i]
    let mut is_filleted = vec![false; n];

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
        let cos_turn = u_in.dot(u_out).clamp(-1.0, 1.0);
        if cos_turn >= cos_fillet {
            continue; // already gentle/smooth
        }
        let len_prev = arc_lens[prev];
        let len_next = arc_lens[i];
        if len_prev.min(len_next) < 10.0 {
            continue; // avoid bunching on already-tiny segments
        }

        // Choose the fillet setback distance (em units) that best fits the
        // unblurred raster edge; default to a crisp 12 em-unit fillet so
        // nodes never bunch into microscopic pairs.
        let mut best_r = 12.0_f64;
        if let (Some(rt), Some(left)) = (raster, ink_left) {
            let mut best_loss = f64::INFINITY;
            for &cand_r in &[10.0_f64, 15.0, 22.0] {
                let ta = (cand_r / len_prev).clamp(0.03, 0.28);
                let tb = (cand_r / len_next).clamp(0.03, 0.28);
                let (p_a, d_a) = cubic_eval(&segs[prev], 1.0 - ta);
                let (p_b, d_b) = cubic_eval(&segs[i], tb);
                let (la, lb) = (d_a.hypot(), d_b.hypot());
                if la < 1e-6 || lb < 1e-6 {
                    continue;
                }
                let fillet =
                    build_fillet_cubic(p_a, d_a / la, p_b, d_b / lb, p);
                let loss = segment_raster_loss(rt, &fillet, scale, left);
                if loss < best_loss {
                    best_loss = loss;
                    best_r = cand_r;
                }
            }
        }
        t_end[prev] = (best_r / len_prev).clamp(0.03, 0.28);
        t_start[i] = (best_r / len_next).clamp(0.03, 0.28);
        is_filleted[i] = true;
    }

    // Build trimmed original segments first.
    let trimmed: Vec<[Point; 4]> = (0..n)
        .map(|i| sub_cubic(&segs[i], t_start[i], 1.0 - t_end[i]))
        .collect();

    // Interleave trimmed segments with smooth fillet arcs at filleted vertices.
    let mut out: Vec<[Point; 4]> = Vec::with_capacity(n * 2);
    let mut out_hv_lines: Vec<bool> = Vec::with_capacity(n * 2);
    for i in 0..n {
        if is_filleted[i] {
            let prev = (i + n - 1) % n;
            let s_prev = &trimmed[prev];
            let s_next = &trimmed[i];
            let p_a = s_prev[3];
            let p_b = s_next[0];
            let d_a = p_a - s_prev[2];
            let d_b = s_next[1] - p_b;
            let (la, lb) = (d_a.hypot(), d_b.hypot());
            if la > 1e-6 && lb > 1e-6 && (p_b - p_a).hypot() > 1.0 {
                out.push(build_fillet_cubic(
                    p_a,
                    d_a / la,
                    p_b,
                    d_b / lb,
                    segs[i][0],
                ));
                out_hv_lines.push(false);
            }
        }
        let seg = trimmed[i];
        let keep_line = raw_hv_lines[i] && (seg[3] - seg[0]).hypot() >= 16.0;
        out.push(seg);
        out_hv_lines.push(keep_line);
    }
    (out, out_hv_lines)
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
