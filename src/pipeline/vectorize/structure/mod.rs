// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Structure-decision stage, shadow mode: image [`scale::Scale`],
//! candidate generators ([`candidates`]) and the line-or-curve decision
//! ([`span::span_model`]). They run beside the current plan only when
//! `IMG2BEZ_LOG_CANDIDATES=<path>` is set, write JSONL records to that
//! path, and never change the output.
//!
//! Records (all positions in y-up pixels of the traced image, which is
//! the input image unless it was resampled; `w` and `h` of the `scale`
//! record give its size):
//!
//! - `scale`: image size, font units per pixel, stroke, stroke_thin,
//!   softness, noise (px).
//! - `contour`: index `c`, sample count, perimeter, noise.
//! - `cand`: a candidate of the new generators: kind `k`, `x`, `y`, `alt`
//!   (1 for the standard-error positions of a tangent), evidence.
//! - `det`: an output of the current detectors before the standoff
//!   filters (corners, brackets, straight-run ends, extrema, inflections).
//! - `plan`: a split of the current plan.
//! - `span`: the decision for a probe of `IMG2BEZ_SPAN_PROBES`.
//! - `timing`: milliseconds spent in the shadow stage.
//!
//! `IMG2BEZ_SPAN_PROBES=<path>` names a text file with one probe per line,
//! `id x0 y0 xm ym x1 y1` (same coordinates): a span from (x0, y0) to
//! (x1, y1) through the side of the contour nearest to (xm, ym).

pub(crate) mod candidates;
pub(crate) mod scale;
pub(crate) mod span;

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use image::GrayImage;

use super::fit::{
    PlanOutcome, SAMPLE_SPACING, SplitKind, detect_structure, plan_contour,
    plan_corner_fits,
};
use super::subpixel::SubpixelContour;
use crate::model::config::TraceOptions;

static SINK: OnceLock<Option<Mutex<File>>> = OnceLock::new();

fn sink() -> Option<&'static Mutex<File>> {
    SINK.get_or_init(|| {
        std::env::var("IMG2BEZ_LOG_CANDIDATES").ok().and_then(|p| {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .ok()
                .map(Mutex::new)
        })
    })
    .as_ref()
}

/// True when the shadow stage is switched on.
pub(crate) fn enabled() -> bool {
    sink().is_some()
}

fn num(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.4}")
    } else {
        "null".to_string()
    }
}

struct Log {
    buf: String,
    tag: String,
}

impl Log {
    fn record(
        &mut self,
        kind: &str,
        fields: &[(&str, f64)],
        text: &[(&str, &str)],
    ) {
        self.buf.push_str("{\"tag\":\"");
        self.buf.push_str(&self.tag);
        self.buf.push_str("\",\"kind\":\"");
        self.buf.push_str(kind);
        self.buf.push('"');
        for (k, v) in text {
            self.buf.push_str(&format!(",\"{k}\":\"{v}\""));
        }
        for (k, v) in fields {
            self.buf.push_str(&format!(",\"{k}\":{}", num(*v)));
        }
        self.buf.push_str("}\n");
    }
}

fn split_name(k: SplitKind) -> &'static str {
    match k {
        SplitKind::Corner => "corner",
        SplitKind::Tangent => "tangent",
        SplitKind::ExtremumX => "extremum_x",
        SplitKind::ExtremumY => "extremum_y",
        SplitKind::Inflection => "inflection",
        SplitKind::FitterJoint => "fitter_joint",
    }
}

/// Run the shadow stage on the contours of one image and log it.
pub(crate) fn run(
    gray: &GrayImage,
    threshold: u8,
    config: &TraceOptions,
    contours: &[SubpixelContour],
    raster: Option<&super::refine::RasterTarget>,
    edge_softness: f64,
) {
    let Some(m) = sink() else { return };
    let t0 = Instant::now();
    let (w, h) = gray.dimensions();
    let units_per_px = config.em_height / h as f64;
    let sc = scale::Scale::measure(
        gray,
        threshold,
        config.invert,
        contours,
        units_per_px,
    );
    let ms_scale = t0.elapsed().as_secs_f64() * 1e3;
    let tag = std::env::var("IMG2BEZ_LOG_TAG")
        .unwrap_or_default()
        .replace(['\\', '"'], "_");
    let mut log = Log {
        buf: String::new(),
        tag,
    };
    log.record(
        "scale",
        &[
            ("w", w as f64),
            ("h", h as f64),
            ("units_per_px", sc.units_per_px),
            ("stroke", sc.stroke),
            ("stroke_thin", sc.stroke_thin),
            ("softness", sc.softness),
            ("noise", sc.noise),
            ("contours", contours.len() as f64),
        ],
        &[],
    );
    let t1 = Instant::now();
    let mut rings: Vec<Option<Vec<(f64, f64)>>> = Vec::new();
    for (ci, c) in contours.iter().enumerate() {
        let cs = &sc.contours[ci];
        let det = detect_structure(
            c,
            config.smoothing,
            config.corner_threshold_deg,
            config.corner_smear,
            config.soft_source,
            raster,
            edge_softness,
        );
        let Some(det) = det else {
            rings.push(None);
            continue;
        };
        let plan = plan_contour(
            c,
            config.smoothing,
            config.corner_threshold_deg,
            config.corner_smear,
            config.soft_source,
            raster,
            edge_softness,
        );
        // The corners of the plan where the section fit puts them.
        let corners: Vec<candidates::PlanCorner> = match &plan {
            PlanOutcome::Plan(plan) => plan
                .splits
                .iter()
                .zip(plan_corner_fits(plan))
                .filter(|(s, _)| s.kind == SplitKind::Corner)
                .map(|(s, fit)| candidates::PlanCorner {
                    idx: s.idx,
                    at: fit.map_or(plan.smoothed[s.idx], |f| {
                        (f.point.x, f.point.y)
                    }),
                    bracket: !det.corners.contains(&s.idx),
                })
                .collect(),
            _ => Vec::new(),
        };
        let cf = ci as f64;
        log.record(
            "contour",
            &[
                ("c", cf),
                ("n", det.resampled.len() as f64),
                ("perimeter", cs.perimeter),
                ("noise", cs.noise),
            ],
            &[],
        );
        let input = candidates::RingInput::new(&det, corners, &sc, cs.noise);
        for cand in candidates::generate(&input) {
            let mut f = vec![
                ("c", cf),
                ("x", cand.at.0),
                ("y", cand.at.1),
                ("pos", cand.pos),
                ("alt", if cand.alt { 1.0 } else { 0.0 }),
            ];
            f.extend(cand.evidence.iter().copied());
            log.record("cand", &f, &[("k", cand.kind.name())]);
        }
        // Current detectors before the standoff filters.
        let sm = &det.smoothed;
        let mut cur: Vec<(usize, &str)> =
            det.corners.iter().map(|&i| (i, "corner")).collect();
        cur.extend(det.brackets.iter().map(|s| (s.idx, split_name(s.kind))));
        for &(a, b) in &det.runs {
            cur.push((a, "tangent"));
            cur.push((b, "tangent"));
        }
        cur.extend(det.extra.iter().map(|s| (s.idx, split_name(s.kind))));
        for (i, k) in cur {
            log.record(
                "det",
                &[("c", cf), ("x", sm[i].0), ("y", sm[i].1)],
                &[("k", k)],
            );
        }
        if let PlanOutcome::Plan(plan) = &plan {
            for s in &plan.splits {
                let p = plan.smoothed[s.idx];
                log.record(
                    "plan",
                    &[("c", cf), ("x", p.0), ("y", p.1)],
                    &[("k", split_name(s.kind))],
                );
            }
        }
        rings.push(Some(det.resampled));
    }
    let ms_cand = t1.elapsed().as_secs_f64() * 1e3;
    probes(&mut log, &sc, &rings);
    log.record(
        "timing",
        &[("ms_scale", ms_scale), ("ms_candidates", ms_cand)],
        &[],
    );
    if let Ok(mut f) = m.lock() {
        let _ = f.write_all(log.buf.as_bytes());
    }
}

/// Run `span_model` on the probes of `IMG2BEZ_SPAN_PROBES`.
fn probes(log: &mut Log, sc: &scale::Scale, rings: &[Option<Vec<(f64, f64)>>]) {
    let Ok(path) = std::env::var("IMG2BEZ_SPAN_PROBES") else {
        return;
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    let nearest = |ring: &[(f64, f64)], p: (f64, f64)| -> (usize, f64) {
        ring.iter()
            .enumerate()
            .map(|(i, q)| (i, (q.0 - p.0).hypot(q.1 - p.1)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, f64::INFINITY))
    };
    for line in text.lines() {
        let v: Vec<&str> = line.split_whitespace().collect();
        if v.len() != 7 {
            continue;
        }
        let f: Vec<f64> =
            v[1..].iter().filter_map(|s| s.parse().ok()).collect();
        if f.len() != 6 {
            continue;
        }
        let (p0, pm, p1) = ((f[0], f[1]), (f[2], f[3]), (f[4], f[5]));
        let best = rings
            .iter()
            .enumerate()
            .filter_map(|(ci, r)| r.as_ref().map(|r| (ci, r)))
            .map(|(ci, r)| {
                let a = nearest(r, p0);
                let b = nearest(r, p1);
                (ci, r, a, b, a.1 + b.1)
            })
            .min_by(|x, y| x.4.total_cmp(&y.4));
        let Some((ci, ring, (a, _), (b, _), dsum)) = best else {
            continue;
        };
        let n = ring.len();
        if a == b || n < 4 {
            continue;
        }
        let (mi, _) = nearest(ring, pm);
        let fwd_len = (b + n - a) % n;
        let in_fwd = (mi + n - a) % n <= fwd_len;
        let samples: Vec<(f64, f64)> = if in_fwd {
            (1..fwd_len).map(|k| ring[(a + k) % n]).collect()
        } else {
            let len = (a + n - b) % n;
            (1..len).map(|k| ring[(a + n - k) % n]).collect()
        };
        let cs = &sc.contours[ci];
        let Some(d) = span::span_model(
            &samples,
            p0,
            p1,
            sc.softness,
            cs.noise,
            cs.perimeter,
        ) else {
            continue;
        };
        log.record(
            "span",
            &[
                ("c", ci as f64),
                ("samples", samples.len() as f64),
                ("end_dist", dsum),
                ("line_rms", d.line_rms),
                ("line_max", d.line_max),
                ("cubic_rms", d.cubic_rms),
                ("cubic_max", d.cubic_max),
                ("llr", d.llr),
                ("spacing", SAMPLE_SPACING),
            ],
            &[
                ("id", v[0]),
                ("model", if d.is_curve() { "cubic" } else { "line" }),
            ],
        );
    }
}
