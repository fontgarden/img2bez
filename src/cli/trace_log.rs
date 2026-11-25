// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Opt-in JSONL logging for single-glyph and masters traces.

use super::{Cli, effective_profile, profile_name};
use img2bez::TraceOptions;
use std::path::{Path, PathBuf};

/// Lowercase name of a [`img2bez::TraceMode`] for the trace log.
fn mode_name(m: img2bez::TraceMode) -> &'static str {
    match m {
        img2bez::TraceMode::Default => "default",
        img2bez::TraceMode::Smooth => "smooth",
        img2bez::TraceMode::SmoothG2 => "smooth-g2",
        img2bez::TraceMode::LineOnly => "line",
        _ => "unknown",
    }
}

/// The data-collection log path: `--log` if given, else the `IMG2BEZ_LOG`
/// environment variable. `None` disables logging (the default).
pub(super) fn effective_log_path(cli: &Cli) -> Option<PathBuf> {
    cli.log
        .clone()
        .or_else(|| std::env::var_os("IMG2BEZ_LOG").map(PathBuf::from))
}

/// Stable 64-bit FNV-1a hash of the image bytes (hex): identifies a source
/// image across runs without pulling in a crypto dependency.
fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

/// The settings actually applied to a trace, for the data-collection log.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct TraceLogSettings<'a> {
    /// Forced/declared profile (`--profile`).
    profile: &'a str,
    /// Class the image statistics detected (`ImageStats::classify`).
    auto_profile: &'a str,
    /// Profile whose pre-blur actually applied (forced, else auto-detected).
    effective_profile: &'a str,
    auto_pre_blur: bool,
    accuracy: f64,
    pre_blur: f64,
    smoothing: f64,
    corner_threshold: f64,
    mode: &'a str,
    style: &'a str,
    grid: i32,
    refine: bool,
}

/// Output-shape summary of a trace, for the data-collection log.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct TraceLogOutput {
    contours: usize,
    on_curve: usize,
    off_curve: usize,
    /// Reference-free judge's verdict (repro IoU + structural regularizers).
    judge: img2bez::judge::Judgement,
}

/// One JSONL line in the data-collection log: an image's no-reference
/// features, the settings used, and the resulting point counts.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct TraceLogRecord<'a> {
    /// Record schema version (bump when fields change).
    schema: u32,
    /// Unix seconds.
    ts: u64,
    /// `trace` (single glyph) or `masters`.
    command: &'a str,
    glyph: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    unicode: Option<&'a str>,
    image: &'a str,
    image_hash: String,
    image_bytes: usize,
    features: &'a img2bez::ImageStats,
    settings: TraceLogSettings<'a>,
    output: TraceLogOutput,
    /// Reserved for a future quality/acceptance label. Null for now.
    #[serde(skip_serializing_if = "Option::is_none")]
    label: Option<&'a str>,
}

/// Append `record` as one JSON line to `path`, creating parent dirs and the
/// file as needed.
fn append_jsonl<T: serde::Serialize>(
    path: &Path,
    record: &T,
) -> std::io::Result<()> {
    use std::io::Write;
    let line = serde_json::to_string(record).map_err(std::io::Error::other)?;
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(f, "{line}")
}

/// Append one trace to the data-collection log (best-effort: a logging
/// failure warns to stderr but never fails the trace).
#[allow(clippy::too_many_arguments)]
pub(super) fn log_trace(
    log_path: &Path,
    command: &str,
    glyph: &str,
    unicode: Option<&str>,
    image_path: &Path,
    bytes: &[u8],
    stats: &img2bez::ImageStats,
    opts: &TraceOptions,
    style_name: &str,
    outline: &img2bez::Outline,
) {
    use std::time::{SystemTime, UNIX_EPOCH};
    let detected = stats.classify();
    let effective = effective_profile(opts, detected);
    let (mut on_curve, mut off_curve) = (0usize, 0usize);
    for c in &outline.contours {
        for p in &c.points {
            if p.kind == img2bez::PointKind::OffCurve {
                off_curve += 1;
            } else {
                on_curve += 1;
            }
        }
    }
    let image = image_path.display().to_string();
    let record = TraceLogRecord {
        schema: 1,
        ts: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        command,
        glyph,
        unicode,
        image: &image,
        image_hash: fnv1a_hex(bytes),
        image_bytes: bytes.len(),
        features: stats,
        settings: TraceLogSettings {
            profile: profile_name(opts.profile),
            auto_profile: profile_name(detected),
            effective_profile: profile_name(effective),
            auto_pre_blur: opts.auto_pre_blur,
            accuracy: opts.fit_accuracy,
            pre_blur: opts.pre_blur,
            smoothing: opts.smoothing,
            corner_threshold: opts.corner_threshold_deg,
            mode: mode_name(opts.mode),
            style: style_name,
            grid: opts.grid,
            refine: opts.refine_raster,
        },
        output: TraceLogOutput {
            contours: outline.contours.len(),
            on_curve,
            off_curve,
            judge: img2bez::judge::judge_source(outline, bytes, opts)
                .unwrap_or_else(|_| img2bez::judge::structure(outline)),
        },
        label: None,
    };
    if let Err(e) = append_jsonl(log_path, &record) {
        eprintln!("  warning     trace log ({}): {e}", log_path.display());
    }
}

/// Read and measure the image only when trace logging is enabled.
pub(super) fn log_file(
    cli: &Cli,
    name: &str,
    input: &Path,
    opts: &TraceOptions,
    outline: &img2bez::Outline,
) {
    if let Some(log_path) = effective_log_path(cli) {
        match std::fs::read(input).map(|b| (img2bez::measure_image(&b).ok(), b))
        {
            Ok((Some(stats), bytes)) => log_trace(
                &log_path,
                "trace",
                name,
                cli.unicode.as_deref(),
                input,
                &bytes,
                &stats,
                opts,
                img2bez::Style::from(cli.style).name(),
                outline,
            ),
            Ok((None, _)) => eprintln!(
                "  warning     trace log: could not measure {}",
                input.display()
            ),
            Err(e) => eprintln!(
                "  warning     trace log: could not read {}: {e}",
                input.display()
            ),
        }
    }
}
