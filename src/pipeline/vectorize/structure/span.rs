// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! One line-or-curve decision for a span of the boundary (shadow mode).
//!
//! `llr = D(Line) - D(Cubic) - beta * ln N_c` with
//! `D(m) = (N / n) * sum r_k^2 / (2 sigma^2)`: `r_k` the distance of raw
//! sample k to the fitted primitive, `sigma` the noise, `N` the arc length
//! in softness units, `n` the sample count, `N_c` the contour perimeter in
//! softness units. Curve when `llr > 0`. The ends are fixed; the cubic has
//! free handles (two parameters more than the line).

/// Weight of the parameter penalty (1 is BIC).
pub(crate) const SPAN_BETA: f64 = 1.0;

#[derive(Debug, Clone, Copy)]
pub(crate) struct SpanDecision {
    pub(crate) line_rms: f64,
    pub(crate) line_max: f64,
    pub(crate) cubic_rms: f64,
    pub(crate) cubic_max: f64,
    pub(crate) llr: f64,
}

impl SpanDecision {
    pub(crate) fn is_curve(&self) -> bool {
        self.llr > 0.0
    }
}

fn bez(p: &[(f64, f64); 4], t: f64) -> (f64, f64) {
    let s = 1.0 - t;
    let b = [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t];
    (
        b[0] * p[0].0 + b[1] * p[1].0 + b[2] * p[2].0 + b[3] * p[3].0,
        b[0] * p[0].1 + b[1] * p[1].1 + b[2] * p[2].1 + b[3] * p[3].1,
    )
}

fn bez_d(p: &[(f64, f64); 4], t: f64) -> ((f64, f64), (f64, f64)) {
    let s = 1.0 - t;
    let d1 = [3.0 * s * s, 3.0 * 2.0 * s * t, 3.0 * t * t];
    let q = [
        (p[1].0 - p[0].0, p[1].1 - p[0].1),
        (p[2].0 - p[1].0, p[2].1 - p[1].1),
        (p[3].0 - p[2].0, p[3].1 - p[2].1),
    ];
    let first = (
        d1[0] * q[0].0 + d1[1] * q[1].0 + d1[2] * q[2].0,
        d1[0] * q[0].1 + d1[1] * q[1].1 + d1[2] * q[2].1,
    );
    let r = [
        (q[1].0 - q[0].0, q[1].1 - q[0].1),
        (q[2].0 - q[1].0, q[2].1 - q[1].1),
    ];
    let second = (
        6.0 * (s * r[0].0 + t * r[1].0),
        6.0 * (s * r[0].1 + t * r[1].1),
    );
    (first, second)
}

/// Least-squares cubic with fixed ends through `q` at parameters `u`.
fn fit_cubic(
    q: &[(f64, f64)],
    u: &[f64],
    p0: (f64, f64),
    p3: (f64, f64),
) -> [(f64, f64); 4] {
    let (mut a11, mut a12, mut a22) = (0.0, 0.0, 0.0);
    let (mut r1, mut r2) = ((0.0, 0.0), (0.0, 0.0));
    for (k, &t) in u.iter().enumerate() {
        let s = 1.0 - t;
        let b0 = s * s * s;
        let b1 = 3.0 * s * s * t;
        let b2 = 3.0 * s * t * t;
        let b3 = t * t * t;
        let rx = q[k].0 - b0 * p0.0 - b3 * p3.0;
        let ry = q[k].1 - b0 * p0.1 - b3 * p3.1;
        a11 += b1 * b1;
        a12 += b1 * b2;
        a22 += b2 * b2;
        r1.0 += b1 * rx;
        r1.1 += b1 * ry;
        r2.0 += b2 * rx;
        r2.1 += b2 * ry;
    }
    let det = a11 * a22 - a12 * a12;
    let third = |a: (f64, f64), b: (f64, f64), f: f64| {
        (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f)
    };
    if det.abs() < 1e-12 {
        return [p0, third(p0, p3, 1.0 / 3.0), third(p0, p3, 2.0 / 3.0), p3];
    }
    let p1 = (
        (a22 * r1.0 - a12 * r2.0) / det,
        (a22 * r1.1 - a12 * r2.1) / det,
    );
    let p2 = (
        (a11 * r2.0 - a12 * r1.0) / det,
        (a11 * r2.1 - a12 * r1.1) / det,
    );
    [p0, p1, p2, p3]
}

/// Decide line or cubic for the raw samples `q` of a span from `p0` to
/// `p1` (the ends, fixed). `softness`, `noise` and `perimeter` (px) come
/// from the image scale.
pub(crate) fn span_model(
    q: &[(f64, f64)],
    p0: (f64, f64),
    p1: (f64, f64),
    softness: f64,
    noise: f64,
    perimeter: f64,
) -> Option<SpanDecision> {
    let n = q.len();
    if n < 2 {
        return None;
    }
    // Chord-length parameters.
    let mut u = Vec::with_capacity(n);
    let mut acc = 0.0;
    let mut prev = p0;
    for &p in q {
        acc += (p.0 - prev.0).hypot(p.1 - prev.1);
        u.push(acc);
        prev = p;
    }
    let arc = acc + (p1.0 - prev.0).hypot(p1.1 - prev.1);
    if arc < 1e-9 {
        return None;
    }
    for t in &mut u {
        *t /= arc;
    }
    // Line: distance to the chord segment.
    let (cx, cy) = (p1.0 - p0.0, p1.1 - p0.1);
    let cl2 = cx * cx + cy * cy;
    let line_r: Vec<f64> = q
        .iter()
        .map(|p| {
            let t = if cl2 > 1e-18 {
                (((p.0 - p0.0) * cx + (p.1 - p0.1) * cy) / cl2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (p.0 - p0.0 - t * cx).hypot(p.1 - p0.1 - t * cy)
        })
        .collect();
    // Cubic: least squares with Newton reparametrization.
    let mut c = fit_cubic(q, &u, p0, p1);
    for _ in 0..4 {
        for (k, t) in u.iter_mut().enumerate() {
            let b = bez(&c, *t);
            let (d1, d2) = bez_d(&c, *t);
            let e = (b.0 - q[k].0, b.1 - q[k].1);
            let num = e.0 * d1.0 + e.1 * d1.1;
            let den = d1.0 * d1.0 + d1.1 * d1.1 + e.0 * d2.0 + e.1 * d2.1;
            if den.abs() > 1e-12 {
                *t = (*t - num / den).clamp(0.0, 1.0);
            }
        }
        c = fit_cubic(q, &u, p0, p1);
    }
    let cubic_r: Vec<f64> = q
        .iter()
        .zip(&u)
        .map(|(p, &t)| {
            let b = bez(&c, t);
            (b.0 - p.0).hypot(b.1 - p.1)
        })
        .collect();
    let e = softness.max(1.0);
    let sigma2 = noise * noise;
    let big_n = arc / e;
    let d = |r: &[f64]| {
        big_n / n as f64 * r.iter().map(|v| v * v).sum::<f64>() / (2.0 * sigma2)
    };
    let rms =
        |r: &[f64]| (r.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
    let mx = |r: &[f64]| r.iter().fold(0.0f64, |m, v| m.max(*v));
    let nc = (perimeter / e).max(2.0);
    Some(SpanDecision {
        line_rms: rms(&line_r),
        line_max: mx(&line_r),
        cubic_rms: rms(&cubic_r),
        cubic_max: mx(&cubic_r),
        llr: d(&line_r) - d(&cubic_r) - SPAN_BETA * nc.ln(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_and_arc() {
        let line: Vec<(f64, f64)> = (1..100)
            .map(|k| (k as f64, 0.01 * ((k * 7) % 3) as f64))
            .collect();
        let d = span_model(&line, (0.0, 0.0), (100.0, 0.0), 1.7, 0.02, 1000.0)
            .unwrap();
        assert!(!d.is_curve(), "{d:?}");
        // Arc of radius 2000 px over 100 px: sagitta 0.625 px.
        let r = 2000.0f64;
        let arc: Vec<(f64, f64)> = (1..100)
            .map(|k| {
                let x = k as f64 - 50.0;
                (
                    k as f64,
                    (r * r - x * x).sqrt() - (r * r - 2500.0f64).sqrt(),
                )
            })
            .collect();
        let d = span_model(&arc, (0.0, 0.0), (100.0, 0.0), 1.7, 0.02, 1000.0)
            .unwrap();
        assert!(d.is_curve(), "{d:?}");
        assert!(d.cubic_max < 0.05, "{d:?}");
    }
}
