// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Image scale: the lengths that structure decisions are measured in.
//!
//! - `stroke`, `stroke_thin`: twice the distance from the medial ridge of
//!   the ink to the sub-pixel boundary, median and 10th percentile (px).
//! - `softness`: width of the gray ramp at the iso level,
//!   `(paper - ink) / |grad I|`, median over the boundary (px).
//! - `noise`: the 90th percentile of the residual of the raw boundary
//!   against a local quadratic over a window of 4 x softness (px), over
//!   the samples of all contours where the window can see the rendering
//!   error (see `NOISE_MIN_PERIODS`). A percentile and not a standard
//!   deviation (and not the 99th, which reads the corners of rectilinear
//!   glyphs): the error of a rendered boundary is correlated along the
//!   edge. On an edge near a pixel axis the error is a function of the
//!   slowly advancing sub-pixel phase: the local quadratic absorbs it, and
//!   the residual there is zero whatever the error. Before these samples
//!   were excluded, the noise of a rectilinear contour was the 8-bit
//!   quantization floor (0.002 px) while its diagonal edges deviate by
//!   0.05 px.
//!
//! All four are measured, not set. They depend on the image only, so the
//! same glyph rendered at another size gives the same values in em units.

use image::GrayImage;

use crate::pipeline::vectorize::subpixel::SubpixelContour;

/// Window of the local quadratic of the noise estimate, in softness units.
const NOISE_WINDOW_SOFTNESS: f64 = 4.0;
/// Two nearest boundary points of a medial pixel at distance d are on
/// opposite sides of a stroke when they are at least this times d apart
/// (2 for parallel sides; sqrt(3) when the sides meet at 120 degrees).
const OPPOSITE_SIDES: f64 = 1.732;
/// Quantile of the absolute local-quadratic residual taken as the noise.
const NOISE_QUANTILE: f64 = 0.9;
/// Periods of the rendering error per noise window from which the window
/// quadratic keeps at least half of the error in its leave-one-out
/// residual (a sinusoid of random phase: 1.38 periods).
const NOISE_MIN_PERIODS: f64 = 1.38;
/// Fewest residuals that the noise quantile is taken over.
const NOISE_MIN_SAMPLES: usize = 8;
/// Percentiles of the luma histogram taken as the ink and paper levels.
const LEVEL_PERCENTILE: f64 = 0.005;

/// Lengths of one contour.
#[derive(Debug, Clone)]
pub(crate) struct ContourScale {
    /// Arc length of the raw boundary (px).
    pub(crate) perimeter: f64,
    /// Noise of this contour (px); the image value when the contour has
    /// too few samples.
    pub(crate) noise: f64,
}

/// Lengths measured on one image (px of the traced image).
#[derive(Debug, Clone)]
pub(crate) struct Scale {
    /// Font units per image pixel, from the trace options.
    pub(crate) units_per_px: f64,
    pub(crate) stroke: f64,
    pub(crate) stroke_thin: f64,
    pub(crate) softness: f64,
    pub(crate) noise: f64,
    pub(crate) contours: Vec<ContourScale>,
}

impl Scale {
    /// Pixels per em for a font with `upm` units per em.
    #[cfg(test)]
    pub(crate) fn px_per_em(&self, upm: f64) -> f64 {
        upm / self.units_per_px
    }

    /// Measure the scale of `gray` with the iso level `threshold` and the
    /// contours extracted at that level.
    pub(crate) fn measure(
        gray: &GrayImage,
        threshold: u8,
        invert: bool,
        contours: &[SubpixelContour],
        units_per_px: f64,
    ) -> Scale {
        let (stroke, stroke_thin) =
            stroke_widths(gray, threshold, invert, contours);
        let softness = softness(gray, contours);
        let window = NOISE_WINDOW_SOFTNESS * softness.max(1.0);
        // Floor: the position quantum of 8-bit luma on the ramp, as the
        // standard deviation of a uniform quantization error.
        let floor = softness.max(1.0) / (255.0 * 12f64.sqrt());
        // The rendering error of an edge is a periodic function of the
        // sub-pixel phase of the edge, which advances by `s` (the sine of
        // the angle between the edge and the nearer pixel axis) per pixel
        // of arc. The window quadratic absorbs an error that completes too
        // few periods inside the window, so only the samples with at least
        // NOISE_MIN_PERIODS periods per window measure the error; on an
        // axis-aligned edge the residual is zero whatever the error. The
        // error is a property of the rendering, so the noise is pooled
        // over the contours of the image.
        let local: Vec<(f64, f64)> = contours
            .iter()
            .filter_map(|c| local_residuals(&c.points, window))
            .flatten()
            .filter(|(r, _)| r.is_finite())
            .collect();
        let mut pool: Vec<f64> = local
            .iter()
            .filter(|(_, s)| s * window >= NOISE_MIN_PERIODS)
            .map(|(r, _)| r.abs())
            .collect();
        if pool.len() < NOISE_MIN_SAMPLES {
            // A rectilinear image: no sample measures the error.
            pool = local.iter().map(|(r, _)| r.abs()).collect();
        }
        pool.sort_by(f64::total_cmp);
        let noise = if pool.len() < NOISE_MIN_SAMPLES {
            f64::NAN
        } else {
            quantile(&pool, NOISE_QUANTILE).max(floor)
        };
        let contours = contours
            .iter()
            .map(|c| ContourScale {
                perimeter: perimeter(&c.points),
                noise,
            })
            .collect();
        Scale {
            units_per_px,
            stroke,
            stroke_thin,
            softness,
            noise,
            contours,
        }
    }
}

fn perimeter(points: &[(f64, f64)]) -> f64 {
    let n = points.len();
    (0..n)
        .map(|i| {
            let a = points[i];
            let b = points[(i + 1) % n];
            (b.0 - a.0).hypot(b.1 - a.1)
        })
        .sum()
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// Ink mask: true where the pixel is ink at the iso level.
fn ink_mask(gray: &GrayImage, threshold: u8, invert: bool) -> Vec<bool> {
    let iso = threshold as f64 + 0.5;
    gray.pixels()
        .map(|p| {
            let l = p.0[0] as f64;
            if invert { l > iso } else { l < iso }
        })
        .collect()
}

/// Squared distance standing in for "no site" in the distance transform.
const FAR: f64 = 1e12;

/// One-dimensional squared distance transform (Felzenszwalb and
/// Huttenlocher) of `f`, with the index of the nearest site.
fn dt_1d(f: &[f64], d: &mut [f64], site: &mut [usize]) {
    let n = f.len();
    let mut v = vec![0usize; n];
    let mut z = vec![0f64; n + 1];
    let mut k = 0usize;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let mut s;
        loop {
            let p = v[k];
            s = ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64))
                / (2.0 * (q as f64 - p as f64));
            if s <= z[k] {
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    let mut k = 0usize;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let p = v[k];
        d[q] = (q as f64 - p as f64).powi(2) + f[p];
        site[q] = p;
    }
}

/// Stroke width from the medial ridge: for each ridge pixel of the ink
/// distance transform, the distance to the sub-pixel boundary, refined to
/// the ridge line by a tent fit across the ridge. Returns the median and
/// the 10th percentile of twice that distance.
fn stroke_widths(
    gray: &GrayImage,
    threshold: u8,
    invert: bool,
    contours: &[SubpixelContour],
) -> (f64, f64) {
    // The distance transform breaks ties between equidistant background
    // pixels in scan order, so the ridge pixels of a mirrored image are
    // not the mirrored ridge pixels. The widths are pooled over the image
    // and its three mirror and half-turn images: the pool is the same for
    // every image of that group.
    let (iw, ih) = gray.dimensions();
    let (fw, fh) = (iw as f64, ih as f64);
    let mut widths = Vec::new();
    for (fx, fy) in [(false, false), (true, false), (false, true), (true, true)]
    {
        let mut img = gray.clone();
        if fx {
            image::imageops::flip_horizontal_in_place(&mut img);
        }
        if fy {
            image::imageops::flip_vertical_in_place(&mut img);
        }
        let cs: Vec<SubpixelContour> = contours
            .iter()
            .map(|c| SubpixelContour {
                points: c
                    .points
                    .iter()
                    .map(|&(x, y)| {
                        (
                            if fx { fw - x } else { x },
                            if fy { fh - y } else { y },
                        )
                    })
                    .collect(),
            })
            .collect();
        widths.extend(ridge_widths(&img, threshold, invert, &cs));
    }
    widths.sort_by(f64::total_cmp);
    (quantile(&widths, 0.5), quantile(&widths, 0.1))
}

/// Twice the ridge distance of every medial pixel of one image.
fn ridge_widths(
    gray: &GrayImage,
    threshold: u8,
    invert: bool,
    contours: &[SubpixelContour],
) -> Vec<f64> {
    let (w, h) = gray.dimensions();
    let (w, h) = (w as usize + 2, h as usize + 2);
    // Padded mask: a background border of one pixel.
    let inner = ink_mask(gray, threshold, invert);
    let ink = |x: usize, y: usize| -> bool {
        x >= 1
            && y >= 1
            && x < w - 1
            && y < h - 1
            && inner[(y - 1) * (w - 2) + (x - 1)]
    };
    // Squared distance to the nearest background pixel centre, with the
    // nearest background pixel (feature transform).
    let mut col_d = vec![0f64; w * h];
    let mut col_site = vec![0usize; w * h];
    {
        let mut f = vec![0f64; h];
        let mut d = vec![0f64; h];
        let mut s = vec![0usize; h];
        for x in 0..w {
            for (y, v) in f.iter_mut().enumerate() {
                *v = if ink(x, y) { FAR } else { 0.0 };
            }
            dt_1d(&f, &mut d, &mut s);
            for y in 0..h {
                col_d[y * w + x] = d[y];
                col_site[y * w + x] = s[y];
            }
        }
    }
    let mut dist2 = vec![0f64; w * h];
    let mut feat = vec![(0usize, 0usize); w * h];
    {
        let mut d = vec![0f64; w];
        let mut s = vec![0usize; w];
        for y in 0..h {
            let f: Vec<f64> = (0..w).map(|x| col_d[y * w + x]).collect();
            dt_1d(&f, &mut d, &mut s);
            for x in 0..w {
                dist2[y * w + x] = d[x];
                let sx = s[x];
                feat[y * w + x] = (sx, col_site[y * w + sx]);
            }
        }
    }
    let dist = |x: usize, y: usize| dist2[y * w + x].sqrt();

    // Boundary points binned on a grid in padded pixel-centre coordinates
    // (contour points are y-up with pixel centres at +0.5).
    const CELL: f64 = 4.0;
    let gw = (w as f64 / CELL).ceil() as usize + 1;
    let gh = (h as f64 / CELL).ceil() as usize + 1;
    let mut grid: Vec<Vec<(f64, f64)>> = vec![Vec::new(); gw * gh];
    let img_h = (h - 2) as f64;
    for c in contours {
        for &(x, y_up) in &c.points {
            let px = x - 0.5 + 1.0;
            let py = (img_h - y_up) - 0.5 + 1.0;
            let gx = ((px / CELL).floor().max(0.0) as usize).min(gw - 1);
            let gy = ((py / CELL).floor().max(0.0) as usize).min(gh - 1);
            grid[gy * gw + gx].push((px, py));
        }
    }
    // Distance from pixel (x, y) to the boundary: search the cells around
    // its nearest background pixel.
    let boundary_dist = |x: usize, y: usize| -> f64 {
        let (fx, fy) = feat[y * w + x];
        let (cx, cy) = (x as f64, y as f64);
        let gx = (fx as f64 / CELL).floor() as isize;
        let gy = (fy as f64 / CELL).floor() as isize;
        let mut best = f64::INFINITY;
        for oy in -1..=1 {
            for ox in -1..=1 {
                let (qx, qy) = (gx + ox, gy + oy);
                if qx < 0 || qy < 0 || qx >= gw as isize || qy >= gh as isize {
                    continue;
                }
                for &(px, py) in &grid[qy as usize * gw + qx as usize] {
                    best = best.min((px - cx).hypot(py - cy));
                }
            }
        }
        if best.is_finite() {
            best
        } else {
            dist(x, y) - 0.5
        }
    };
    let dirs: [(isize, isize); 2] = [(1, 0), (0, 1)];
    let mut widths = Vec::new();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            if !ink(x, y) {
                continue;
            }
            let d0 = dist(x, y);
            if d0 < 1.5 {
                continue;
            }
            // A medial pixel of a stroke: its nearest background pixel and
            // that of a neighbour lie on opposite sides of the stroke. The
            // branches of the medial axis into corners (sides at 90 degrees
            // or less) do not count.
            // Both neighbours on each axis are tested, so that a mirrored
            // image finds the same medial pixels.
            let f = feat[y * w + x];
            let opposite = |dx: isize, dy: isize| {
                let g = feat[(y as isize + dy) as usize * w
                    + (x as isize + dx) as usize];
                let sep =
                    (f.0 as f64 - g.0 as f64).hypot(f.1 as f64 - g.1 as f64);
                sep >= (OPPOSITE_SIDES * d0).max(2.0)
            };
            let Some(&(dx, dy)) = dirs
                .iter()
                .find(|&&(dx, dy)| opposite(dx, dy) || opposite(-dx, -dy))
            else {
                continue;
            };
            let f0 = boundary_dist(x, y);
            let fp = boundary_dist(
                (x as isize + dx) as usize,
                (y as isize + dy) as usize,
            );
            let fm = boundary_dist(
                (x as isize - dx) as usize,
                (y as isize - dy) as usize,
            );
            // Tent peak through three samples across the ridge.
            let peak = f0 + (fp - fm).abs() / 2.0;
            widths.push(2.0 * peak.max(f0));
        }
    }
    widths
}

/// Ramp width at the iso level: `(paper - ink) / |grad|` at each boundary
/// point, median.
fn softness(gray: &GrayImage, contours: &[SubpixelContour]) -> f64 {
    let (w, h) = gray.dimensions();
    if w < 3 || h < 3 {
        return f64::NAN;
    }
    let mut lumas: Vec<f64> = gray.pixels().map(|p| p.0[0] as f64).collect();
    lumas.sort_by(f64::total_cmp);
    let lo = quantile(&lumas, LEVEL_PERCENTILE);
    let hi = quantile(&lumas, 1.0 - LEVEL_PERCENTILE);
    let range = hi - lo;
    if range <= 0.0 {
        return f64::NAN;
    }
    let lum = |x: i64, y: i64| -> f64 {
        let x = x.clamp(0, w as i64 - 1) as u32;
        let y = y.clamp(0, h as i64 - 1) as u32;
        gray.get_pixel(x, y).0[0] as f64
    };
    // Central-difference gradient at a pixel.
    let grad = |x: i64, y: i64| -> (f64, f64) {
        (
            (lum(x + 1, y) - lum(x - 1, y)) / 2.0,
            (lum(x, y + 1) - lum(x, y - 1)) / 2.0,
        )
    };
    let img_h = h as f64;
    let mut ramps = Vec::new();
    for c in contours {
        for &(x, y_up) in &c.points {
            // Pixel-index coordinates (y down, centres at integers).
            let px = x - 0.5;
            let py = (img_h - y_up) - 0.5;
            let x0 = px.floor();
            let y0 = py.floor();
            let (tx, ty) = (px - x0, py - y0);
            let (x0, y0) = (x0 as i64, y0 as i64);
            let mut g = (0.0, 0.0);
            for (ox, oy, wt) in [
                (0, 0, (1.0 - tx) * (1.0 - ty)),
                (1, 0, tx * (1.0 - ty)),
                (0, 1, (1.0 - tx) * ty),
                (1, 1, tx * ty),
            ] {
                let gi = grad(x0 + ox, y0 + oy);
                g.0 += wt * gi.0;
                g.1 += wt * gi.1;
            }
            let m = g.0.hypot(g.1);
            if m > 1e-9 {
                ramps.push(range / m);
            }
        }
    }
    ramps.sort_by(f64::total_cmp);
    quantile(&ramps, 0.5)
}

/// Local residuals of one raw ring: at each point, the signed offset of
/// the point from a quadratic fitted (without the point) to the normal
/// offsets of the points within half the window on each side, scaled by
/// the prediction variance of the fit, and the phase rate of the window
/// chord (the smaller of its absolute direction components). NaN where
/// the fit is undefined; `None` for a ring too short for the window.
pub(super) fn local_residuals(
    points: &[(f64, f64)],
    window: f64,
) -> Option<Vec<(f64, f64)>> {
    let n = points.len();
    if n < 16 {
        return None;
    }
    let mut cum = Vec::with_capacity(n + 1);
    cum.push(0.0);
    for i in 0..n {
        let a = points[i];
        let b = points[(i + 1) % n];
        cum.push(cum[i] + (b.0 - a.0).hypot(b.1 - a.1));
    }
    let total = cum[n];
    let half = window / 2.0;
    if total < 4.0 * window {
        return None;
    }
    let arc = |i: usize, k: isize| -> f64 {
        // Signed arc length from point i to point i + k.
        let j = (i as isize + k).rem_euclid(n as isize) as usize;
        let d = cum[j] - cum[i];
        if k >= 0 {
            if d < 0.0 { d + total } else { d }
        } else if d > 0.0 {
            d - total
        } else {
            d
        }
    };
    let mut res = vec![(f64::NAN, 0.0); n];
    for i in 0..n {
        let mut lo = -1isize;
        while arc(i, lo - 1) >= -half && (-lo as usize) < n / 4 {
            lo -= 1;
        }
        let mut hi = 1isize;
        while arc(i, hi + 1) <= half && (hi as usize) < n / 4 {
            hi += 1;
        }
        let pa = points[(i as isize + lo).rem_euclid(n as isize) as usize];
        let pb = points[(i as isize + hi).rem_euclid(n as isize) as usize];
        let (tx, ty) = (pb.0 - pa.0, pb.1 - pa.1);
        let tl = tx.hypot(ty);
        if tl < 1e-9 {
            continue;
        }
        let (tx, ty) = (tx / tl, ty / tl);
        let c = points[i];
        // Phase rate: the smaller of the rates of the two halves of the
        // window, so that a corner between two edges along the pixel axes
        // (a diagonal window chord) does not count as a sloped edge.
        let rate = |a: (f64, f64), b: (f64, f64)| {
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let l = dx.hypot(dy);
            if l < 1e-9 {
                0.0
            } else {
                (dx.abs() / l).min(dy.abs() / l)
            }
        };
        let s_rate = rate(pa, c).min(rate(c, pb));
        // Local frame: t along the chord, u normal, origin at point i.
        let frame = |p: (f64, f64)| {
            let (dx, dy) = (p.0 - c.0, p.1 - c.1);
            (dx * tx + dy * ty, -dx * ty + dy * tx)
        };
        let mut s = [0f64; 5];
        let mut r = [0f64; 3];
        let mut m = 0usize;
        for k in lo..=hi {
            if k == 0 {
                continue;
            }
            let (t, u) =
                frame(points[(i as isize + k).rem_euclid(n as isize) as usize]);
            let mut tp = 1.0;
            for item in &mut s {
                *item += tp;
                tp *= t;
            }
            r[0] += u;
            r[1] += u * t;
            r[2] += u * t * t;
            m += 1;
        }
        if m < 5 {
            continue;
        }
        // Normal equations [s0 s1 s2; s1 s2 s3; s2 s3 s4] a = r.
        let a = [[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]];
        let Some(inv) = inverse3(&a) else { continue };
        // Prediction at t = 0 is the constant term; its variance factor
        // is inv[0][0].
        let c0 = inv[0][0] * r[0] + inv[0][1] * r[1] + inv[0][2] * r[2];
        res[i] = (-c0 / (1.0 + inv[0][0]).sqrt(), s_rate);
    }
    Some(res)
}

pub(super) fn inverse3(a: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = |r0: usize, c0: usize, r1: usize, c1: usize| {
        a[r0][c0] * a[r1][c1] - a[r0][c1] * a[r1][c0]
    };
    Some([
        [
            inv(1, 1, 2, 2) / det,
            -inv(0, 1, 2, 2) / det,
            inv(0, 1, 1, 2) / det,
        ],
        [
            -inv(1, 0, 2, 2) / det,
            inv(0, 0, 2, 2) / det,
            -inv(0, 0, 1, 2) / det,
        ],
        [
            inv(1, 0, 2, 1) / det,
            -inv(0, 0, 2, 1) / det,
            inv(0, 0, 1, 1) / det,
        ],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::vectorize::subpixel::extract_iso_contours;

    /// A filled disc of radius `r` (px) with box-filtered edges, blurred by
    /// `blur` (gaussian sigma, px).
    fn bar(w: u32, h: u32, x0: f64, x1: f64, blur: f32) -> GrayImage {
        let img = GrayImage::from_fn(w, h, |x, y| {
            let cov_x =
                ((x as f64 + 1.0).min(x1) - (x as f64).max(x0)).clamp(0.0, 1.0);
            let cov_y = if y > 10 && y < h - 10 { 1.0 } else { 0.0 };
            image::Luma([(255.0 * (1.0 - cov_x * cov_y)).round() as u8])
        });
        if blur > 0.0 {
            image::imageops::blur(&img, blur)
        } else {
            img
        }
    }

    fn measure(img: &GrayImage) -> Scale {
        let contours = extract_iso_contours(img, 127, false, 4.0);
        Scale::measure(img, 127, false, &contours, 1.0)
    }

    #[test]
    fn stroke_of_a_bar() {
        for width in [20.3, 41.0, 63.7] {
            let s = measure(&bar(160, 300, 40.0, 40.0 + width, 0.0));
            assert!((s.stroke - width).abs() < 0.6, "{width}: {}", s.stroke);
            assert_eq!(s.px_per_em(1000.0), 1000.0);
        }
    }

    #[test]
    fn softness_grows_with_blur() {
        let sharp = measure(&bar(160, 300, 40.0, 90.0, 0.0));
        let soft = measure(&bar(160, 300, 40.0, 90.0, 4.0));
        assert!(
            sharp.softness > 1.0 && sharp.softness < 2.5,
            "{}",
            sharp.softness
        );
        // Gaussian ramp: sqrt(2 pi) x sigma.
        assert!((soft.softness - 10.0).abs() < 1.5, "{}", soft.softness);
        assert!(sharp.noise < 0.1, "{}", sharp.noise);
    }
}
