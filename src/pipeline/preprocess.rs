// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Image-level preparation for tracing: resolution recovery, source-class
//! pre-blur, threshold resolution, and the glue that runs the prepared
//! pixels through the sub-pixel pipeline into an [`Outline`].

use kurbo::{BezPath, PathEl};
use std::time::Instant;

use crate::io::bitmap;
use crate::ml::image_stats;
use crate::model::config::{ThresholdMethod, TraceOptions};
use crate::model::error::TraceError;
use crate::model::outline::Outline;
use crate::model::trace_mode;
use crate::pipeline::{cleanup, vectorize};

/// Prepare a raw grayscale image and trace it with the sub-pixel pipeline.
pub(crate) fn trace_luma(
    raw: image::GrayImage,
    config: &TraceOptions,
    t_start: Option<Instant>,
) -> Result<Outline, TraceError> {
    config.validate()?;
    if raw.width() == 0 || raw.height() == 0 {
        return Err(TraceError::NoContours);
    }
    let (raw, unblurred, threshold, (upscaled, soft)) =
        preprocess_luma_with_unblurred(raw, config);
    let mut config = config.clone();
    config.corner_smear = upscaled;
    config.soft_source = soft;
    let mut outline = trace_subpixel_pipeline(
        raw,
        unblurred.as_ref(),
        threshold,
        &config,
        t_start,
    )?;
    outline.normalize_starts(config.rtl_start);
    Ok(outline)
}

/// Image-level preparation shared by every trace: recover true resolution,
/// apply the source-class pre-blur, resolve the ink threshold. The masters
/// flow preprocesses each master with this, then traces the set jointly.
pub(crate) fn preprocess_luma(
    raw: image::GrayImage,
    config: &TraceOptions,
) -> (image::GrayImage, u8, (bool, bool)) {
    let (img, _unblurred, threshold, flags) =
        preprocess_luma_with_unblurred(raw, config);
    (img, threshold, flags)
}

/// [`preprocess_luma`] that also retains the unblurred grayscale image
/// whenever `pre_blur` ran, so post-fit handle refinement can score against
/// the crisp source ink edge.
fn preprocess_luma_with_unblurred(
    raw: image::GrayImage,
    config: &TraceOptions,
) -> (image::GrayImage, Option<image::GrayImage>, u8, (bool, bool)) {
    // Nearest-neighbor upscaled sources quantize the anti-aliasing into
    // uniform blocks; recover the true resolution before tracing.
    let mut raw = raw;
    while let Some((downscaled, k)) = downscale_if_blocked(&raw) {
        if config.verbose {
            eprintln!(
                "  Detect      uniform {k}x{k} blocks; downscaling to {}x{}",
                downscaled.width(),
                downscaled.height()
            );
        }
        raw = downscaled;
    }
    // Smooth-upscale small glyphs so the sub-pixel tracer sees anti-aliased
    // ramps, not stair-stepped pixel blocks.
    let mut upscaled_lowres = false;
    if let Some(upscaled) = upscale_if_lowres(&raw) {
        if config.verbose {
            eprintln!(
                "  Detect      low-res glyph; smooth-upscaling to {}x{}",
                upscaled.width(),
                upscaled.height()
            );
        }
        raw = upscaled;
        upscaled_lowres = true;
    }
    // The ink and paper levels are properties of the source: measure the
    // threshold before the pre-blur, which lifts the core of a stroke
    // thinner than the blur and would move the ink level with it.
    let threshold = bitmap::resolve_threshold(&raw, config);
    // Pre-blur clears soft-scan edge texture before contour extraction.
    // Explicit `pre_blur` wins; otherwise Photo profile (forced or, with
    // `auto_pre_blur`, classified soft) gets a resolution-scaled blur.
    let pre_blur = if config.pre_blur > 0.0 {
        config.pre_blur
    } else if config.profile.applies_pre_blur() || config.auto_pre_blur {
        let stats = image_stats::measure(&raw);
        let photo = config.profile.applies_pre_blur()
            || (config.auto_pre_blur && stats.classify().applies_pre_blur());
        if photo {
            photo_pre_blur_sigma(stats.extent_px)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let unblurred = if pre_blur > 0.0 {
        if config.verbose {
            let how = if config.profile.applies_pre_blur() {
                "photo"
            } else {
                "auto"
            };
            eprintln!("  Pre-blur    sigma {pre_blur:.1} ({how})");
        }
        let crisp = raw.clone();
        raw = image::imageops::blur(&raw, pre_blur as f32);
        Some(crisp)
    } else {
        None
    };
    (raw, unblurred, threshold, (upscaled_lowres, pre_blur > 0.0))
}

/// Resolution-scaled pre-blur sigma (px) for Photo handling: ~1.6% of ink
/// extent, clamped — enough to erase soft-scan edge wobble (spurious stem
/// extrema) while real structure survives; more over-blurs terminals.
fn photo_pre_blur_sigma(extent_px: u32) -> f64 {
    const BLUR_FRACTION: f64 = 0.016;
    const BLUR_MIN: f64 = 2.0;
    const BLUR_MAX: f64 = 16.0;
    (extent_px as f64 * BLUR_FRACTION).clamp(BLUR_MIN, BLUR_MAX)
}

/// The block size of a nearest-neighbor upscale, or `None` for an image at
/// its native resolution.
///
/// A *transition* is a pixel boundary where two neighbors differ: column
/// `x` holds one when some row has `img[x - 1] != img[x]`, and row `y`
/// likewise. A nearest-neighbor upscale by `k` (from the canvas origin)
/// puts every transition on a multiple of `k`, so the candidate block size
/// is the greatest common divisor of all transition positions and of the
/// canvas size. This is exact: one pixel that breaks a block gives 1.
///
/// A common divisor alone is not evidence. A bilevel render of a glyph
/// made only of axis-aligned straight edges (I, l, H, E at 1000 px per em)
/// has a few edge positions, and design grids often make them share a
/// divisor. Its distinct transition positions are separated by stem and
/// counter widths. An upscaled image keeps the pixel-scale structure of
/// its source (anti-aliasing ramps, stair steps on curves and diagonals),
/// so its distinct positions are mostly exactly one block apart. The
/// block size is accepted when more than half of the gaps between
/// consecutive distinct positions equal it.
fn nn_block_size(img: &image::GrayImage) -> Option<u32> {
    let (w, h) = img.dimensions();
    if w < 2 || h < 2 {
        return None;
    }
    let mut columns = vec![false; w as usize];
    let mut rows = vec![false; h as usize];
    for y in 0..h {
        for x in 0..w {
            let v = img.get_pixel(x, y).0[0];
            if x > 0 && img.get_pixel(x - 1, y).0[0] != v {
                columns[x as usize] = true;
            }
            if y > 0 && img.get_pixel(x, y - 1).0[0] != v {
                rows[y as usize] = true;
            }
        }
    }
    let positions = |marks: &[bool]| -> Vec<u32> {
        marks
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| m.then_some(i as u32))
            .collect()
    };
    let (xs, ys) = (positions(&columns), positions(&rows));
    let k = xs.iter().chain(&ys).fold(gcd(w, h), |g, &p| gcd(g, p));
    if k < 2 {
        return None;
    }
    let (mut block_steps, mut gaps) = (0usize, 0usize);
    for p in [&xs, &ys] {
        for pair in p.windows(2) {
            gaps += 1;
            if pair[1] - pair[0] == k {
                block_steps += 1;
            }
        }
    }
    (2 * block_steps > gaps).then_some(k)
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// If the image is a nearest-neighbor upscale (see [`nn_block_size`]),
/// return the original: one pixel from each block.
fn downscale_if_blocked(
    img: &image::GrayImage,
) -> Option<(image::GrayImage, u32)> {
    let k = nn_block_size(img)?;
    let (w, h) = img.dimensions();
    let down = image::GrayImage::from_fn(w / k, h / k, |x, y| {
        *img.get_pixel(x * k, y * k)
    });
    Some((down, k))
}

/// Glyph extent (px) below which a source counts as low-resolution; sits
/// well under normal font renders so they never trigger smoothing.
const LOWRES_MAX_EXTENT: u32 = 200;
/// Target glyph extent (px) to smooth-upscale a low-res source toward.
const LOWRES_TARGET_EXTENT: u32 = 400;
/// Hard cap on the smoothing upscale factor (guards tiny / blank inputs).
const LOWRES_MAX_FACTOR: f64 = 8.0;

/// Largest canvas (pixels) that the smoothing upscale may produce.
const MAX_UPSCALED_PIXELS: f64 = 4096.0 * 4096.0;

/// Background-relative ink bbox `(min_x, min_y, max_x, max_y)`, or `None` if
/// no ink. Background sampled from the four corners; ink differs by >40
/// levels. Deliberately separate from `image_stats::ink_extent` and the
/// threshold-based `placement::ink_bounds`.
fn ink_bbox(img: &image::GrayImage) -> Option<(u32, u32, u32, u32)> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    let at = |x: u32, y: u32| img.get_pixel(x, y).0[0] as i32;
    let bg = (at(0, 0) + at(w - 1, 0) + at(0, h - 1) + at(w - 1, h - 1)) / 4;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
    let mut found = false;
    for y in 0..h {
        for x in 0..w {
            if (at(x, y) - bg).abs() > 40 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                found = true;
            }
        }
    }
    found.then_some((min_x, min_y, max_x, max_y))
}

/// Smooth-upscale (CatmullRom) a glyph whose extent is below
/// [`LOWRES_MAX_EXTENT`] toward [`LOWRES_TARGET_EXTENT`]; `None` otherwise.
fn upscale_if_lowres(img: &image::GrayImage) -> Option<image::GrayImage> {
    let (min_x, min_y, max_x, max_y) = ink_bbox(img)?;
    let extent = (max_x - min_x).max(max_y - min_y);
    if extent == 0 || extent >= LOWRES_MAX_EXTENT {
        return None;
    }
    let factor = (LOWRES_TARGET_EXTENT as f64 / extent as f64)
        .ceil()
        .min(LOWRES_MAX_FACTOR);
    if factor < 2.0 {
        return None;
    }
    let (w, h) = img.dimensions();
    // The whole canvas is resized, so a large canvas limits the factor.
    let pixel_limit = (MAX_UPSCALED_PIXELS / (w as f64 * h as f64)).sqrt();
    let factor = factor.min(pixel_limit.floor());
    if factor < 2.0 {
        return None;
    }
    let nw = ((w as f64) * factor).round().max(1.0) as u32;
    let nh = ((h as f64) * factor).round().max(1.0) as u32;
    Some(image::imageops::resize(
        img,
        nw,
        nh,
        image::imageops::FilterType::CatmullRom,
    ))
}

fn trace_subpixel_pipeline(
    raw: image::GrayImage,
    unblurred: Option<&image::GrayImage>,
    threshold: u8,
    config: &TraceOptions,
    t_start: Option<Instant>,
) -> Result<Outline, TraceError> {
    let dims = raw.dimensions();
    log_load(dims, "sub-pixel iso", config);
    let (curves, drivers) = vectorize::trace_subpixel_driven(
        &raw,
        threshold,
        config,
        vectorize::oracle::enabled(),
    );
    let scale = config.em_height / dims.1 as f64;
    let mode_raster = (config.mode
        == crate::model::config::TraceMode::SmoothG2
        && config.refine_raster)
        .then(|| {
            vectorize::refine::RasterTarget::new(
                unblurred.unwrap_or(&raw),
                config.invert,
                1.0 / scale,
            )
        });
    finish_trace_with_raster(
        curves,
        dims,
        config,
        t_start,
        drivers,
        mode_raster.as_ref(),
    )
}

fn log_load(dims: (u32, u32), pipeline: &str, config: &TraceOptions) {
    if config.verbose {
        let threshold_name = match config.threshold {
            ThresholdMethod::Otsu => "Otsu".to_string(),
            ThresholdMethod::Fixed(t) => format!("fixed {}", t),
        };
        eprintln!(
            "  Load        {}x{} px, {} threshold, {} pipeline",
            dims.0, dims.1, threshold_name, pipeline
        );
    }
}

/// Run the cleanup passes on the fitted `curves` and build the outline.
/// `drivers` holds the pass driver of every curve (same order), from
/// [`vectorize::fit_contours`]; the cleanup passes run through them.
pub(crate) fn finish_trace(
    curves: Vec<BezPath>,
    dims: (u32, u32),
    config: &TraceOptions,
    t_start: Option<Instant>,
    drivers: Option<Vec<vectorize::driver::PassDriver>>,
) -> Result<Outline, TraceError> {
    finish_trace_with_raster(curves, dims, config, t_start, drivers, None)
}

fn finish_trace_with_raster(
    curves: Vec<BezPath>,
    dims: (u32, u32),
    config: &TraceOptions,
    t_start: Option<Instant>,
    mut drivers: Option<Vec<vectorize::driver::PassDriver>>,
    mode_raster: Option<&vectorize::refine::RasterTarget>,
) -> Result<Outline, TraceError> {
    let h = dims.1;
    let scale = config.em_height / h as f64;
    if curves.is_empty() {
        return Err(TraceError::NoContours);
    }
    let (raw_curves, raw_lines) = count_segments(&curves);
    if config.verbose {
        eprintln!(
            "  Trace       {} contours \u{2192} {} curves + {} lines  (scale \u{00d7}{:.2})",
            curves.len(),
            raw_curves,
            raw_lines,
            scale,
        );
    }

    // ── Post-processing ─────────────────────────────
    let paths = if std::env::var("IMG2BEZ_DEBUG_NO_CLEANUP").is_ok() {
        if config.verbose {
            eprintln!("  Debug       skipping cleanup");
        }
        curves.clone()
    } else {
        cleanup::process(&curves, config, drivers.as_deref_mut())
    };
    if let Some(drivers) = &drivers {
        vectorize::driver::emit_guard(drivers);
        vectorize::driver::emit_structure(drivers);
    }
    let ledgers: Vec<vectorize::oracle::ContourLedger> = drivers
        .into_iter()
        .flatten()
        .filter_map(vectorize::driver::PassDriver::into_ledger)
        .collect();
    if !ledgers.is_empty() {
        vectorize::oracle::emit(&ledgers);
    }

    let mut steps: Vec<&str> = Vec::new();
    if config.fix_direction {
        steps.push("direction");
    }
    if !config.faithful && config.mode != crate::TraceMode::SmoothG2 {
        if config.grid > 0 {
            steps.push("grid snap");
        }
        steps.push("H/V snap");
        if config.chamfer_size > 0.0 {
            steps.push("chamfer");
        }
    }
    if config.verbose && !steps.is_empty() {
        eprintln!("  Clean       {}", steps.join(" \u{00b7} "));
    }
    if config.verbose {
        let (on, off) = count_points(&paths);
        let elapsed = t_start.map(|s| s.elapsed().as_millis()).unwrap_or(0);
        eprintln!(
            "  Result      {} contours \u{00b7} {} points ({} on-curve)  ({}ms)",
            paths.len(),
            on + off,
            on,
            elapsed,
        );
    }

    Ok(trace_mode::apply_with_raster(
        Outline::from_bezpaths(&paths),
        config.mode,
        config.smooth_keep_corner_deg,
        mode_raster,
        scale,
        config.grid.max(0) as f64,
        config.structure_grid.max(0) as f64,
    ))
}

/// Count (curves, lines) segments in a set of BezPaths.
fn count_segments(paths: &[BezPath]) -> (usize, usize) {
    let mut curves = 0;
    let mut lines = 0;
    for path in paths {
        for el in path.elements() {
            match el {
                PathEl::CurveTo(..) => curves += 1,
                PathEl::LineTo(_) => lines += 1,
                _ => {}
            }
        }
    }
    (curves, lines)
}

/// Count (on-curve, off-curve) points for UFO output.
fn count_points(paths: &[BezPath]) -> (usize, usize) {
    let mut on = 0usize;
    let mut off = 0usize;
    for path in paths {
        for el in path.elements() {
            match el {
                PathEl::CurveTo(..) => {
                    on += 1;
                    off += 2;
                }
                PathEl::LineTo(_) => {
                    on += 1;
                }
                PathEl::QuadTo(..) => {
                    on += 1;
                    off += 1;
                }
                _ => {}
            }
        }
    }
    (on, off)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    /// Bilevel H on a design grid: every edge on a multiple of 10 px, the
    /// canvas a multiple of 10 too. The edge positions share the divisor
    /// 10 without the image being an upscale.
    fn straight_sided_h() -> GrayImage {
        GrayImage::from_fn(600, 800, |x, y| {
            let stem = (100..200).contains(&x) || (400..500).contains(&x);
            let bar = (200..400).contains(&x) && (360..440).contains(&y);
            let ink = (stem || bar) && (100..700).contains(&y);
            Luma([if ink { 0 } else { 255 }])
        })
    }

    /// Anti-aliased ring (box-filtered coverage, 4x4 supersampling).
    fn anti_aliased_ring(size: u32) -> GrayImage {
        let c = size as f64 / 2.0;
        let (outer, inner) = (size as f64 * 0.4, size as f64 * 0.25);
        GrayImage::from_fn(size, size, |x, y| {
            let mut ink = 0;
            for sy in 0..4 {
                for sx in 0..4 {
                    let px = x as f64 + (sx as f64 + 0.5) / 4.0 - c;
                    let py = y as f64 + (sy as f64 + 0.5) / 4.0 - c;
                    let r = (px * px + py * py).sqrt();
                    if r <= outer && r >= inner {
                        ink += 1;
                    }
                }
            }
            Luma([255 - (ink * 255 / 16) as u8])
        })
    }

    fn nn_upscale(img: &GrayImage, k: u32) -> GrayImage {
        GrayImage::from_fn(img.width() * k, img.height() * k, |x, y| {
            *img.get_pixel(x / k, y / k)
        })
    }

    fn bilevel(img: &GrayImage) -> GrayImage {
        GrayImage::from_fn(img.width(), img.height(), |x, y| {
            Luma([if img.get_pixel(x, y).0[0] < 128 {
                0
            } else {
                255
            }])
        })
    }

    #[test]
    fn straight_sided_native_glyph_is_not_an_upscale() {
        assert_eq!(nn_block_size(&straight_sided_h()), None);
        assert!(downscale_if_blocked(&straight_sided_h()).is_none());
    }

    #[test]
    fn native_anti_aliased_and_bilevel_curves_are_not_upscales() {
        let ring = anti_aliased_ring(240);
        assert_eq!(nn_block_size(&ring), None);
        assert_eq!(nn_block_size(&bilevel(&ring)), None);
    }

    #[test]
    fn nearest_neighbor_upscales_report_their_block_size() {
        let ring = anti_aliased_ring(120);
        for k in [2, 3, 4] {
            assert_eq!(nn_block_size(&nn_upscale(&ring, k)), Some(k));
            assert_eq!(nn_block_size(&nn_upscale(&bilevel(&ring), k)), Some(k));
        }
        // An upscaled straight-sided glyph has straight edges only; it
        // carries no pixel-scale structure to recover.
        assert_eq!(nn_block_size(&nn_upscale(&straight_sided_h(), 2)), None);
    }

    #[test]
    fn downscale_recovers_the_original_pixels() {
        let ring = anti_aliased_ring(120);
        let (down, k) = downscale_if_blocked(&nn_upscale(&ring, 3)).unwrap();
        assert_eq!(k, 3);
        assert_eq!(down, ring);
        assert!(downscale_if_blocked(&down).is_none());
    }
}
