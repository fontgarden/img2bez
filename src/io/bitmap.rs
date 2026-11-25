// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Grayscale image loading and binarization threshold selection.

use std::path::Path;

use image::{GrayImage, ImageReader};

use crate::model::config::{ThresholdMethod, TraceOptions};
use crate::model::error::TraceError;

/// Load an image as raw (un-thresholded) grayscale.
pub fn load_luma(path: &Path) -> Result<GrayImage, TraceError> {
    Ok(glyph_luma(ImageReader::open(path)?.decode()?))
}

/// Decode an image from memory as raw (un-thresholded) grayscale.
pub fn load_luma_bytes(bytes: &[u8]) -> Result<GrayImage, TraceError> {
    Ok(glyph_luma(image::load_from_memory(bytes)?))
}

// Transparent pixels represent paper. Preserve antialiasing at partial opacity.
fn glyph_luma(image: image::DynamicImage) -> GrayImage {
    if !image.color().has_alpha() {
        return image.into_luma8();
    }
    let pixels = image.into_luma_alpha8();
    GrayImage::from_fn(pixels.width(), pixels.height(), |x, y| {
        let [gray, alpha] = pixels.get_pixel(x, y).0;
        let ink = (u16::from(255 - gray) * u16::from(alpha) + 127) / 255;
        image::Luma([255 - ink as u8])
    })
}

/// Resolve the binarization threshold level for an image.
pub fn resolve_threshold(img: &GrayImage, config: &TraceOptions) -> u8 {
    match config.threshold {
        ThresholdMethod::Fixed(t) => t,
        ThresholdMethod::Otsu => {
            let t = otsu_level(img);
            if config.verbose {
                eprintln!("  Threshold   Otsu = {}", t);
            }
            t
        }
    }
}

/// The ink threshold of an 8-bit grayscale image: the level halfway
/// between the ink level and the paper level.
///
/// Otsu's split (the level that maximizes the between-class variance)
/// separates the ink pixels from the paper pixels. The ink level and the
/// paper level are the most frequent level in each class; edge pixels of
/// anti-aliasing or blur do not move a mode. An anti-aliased or blurred
/// step crosses the midpoint of its two levels at the true edge, so the
/// tracer's iso-level `threshold + 0.5` is put there.
///
/// Otsu's level itself is not an edge level. In a gap of the histogram
/// every level gives the same split, and the first one is returned: 0 for
/// a bilevel image (only 0 and 255), which put every traced edge half a
/// pixel inside the ink.
///
/// Counts and sums are 64-bit, so an image of any size is safe.
pub(crate) fn otsu_level(img: &GrayImage) -> u8 {
    let mut histogram = [0u64; 256];
    for p in img.pixels() {
        histogram[p.0[0] as usize] += 1;
    }
    let total_weight: u64 = histogram.iter().sum();
    let total_sum = histogram
        .iter()
        .enumerate()
        .fold(0f64, |sum, (level, &count)| {
            sum + (level as u64 * count) as f64
        });

    let mut background_sum = 0f64;
    let mut background_weight = 0u64;
    let mut largest_variance = 0f64;
    let mut split = None;
    for (level, &count) in histogram.iter().enumerate() {
        background_weight += count;
        if background_weight == 0 {
            continue;
        }
        let foreground_weight = total_weight - background_weight;
        if foreground_weight == 0 {
            break;
        }
        background_sum += (level as u64 * count) as f64;
        let background_mean = background_sum / background_weight as f64;
        let foreground_mean =
            (total_sum - background_sum) / foreground_weight as f64;
        let variance = background_weight as f64
            * foreground_weight as f64
            * (background_mean - foreground_mean).powi(2);
        if variance > largest_variance {
            largest_variance = variance;
            split = Some(level);
        }
    }
    // A single-level image has no split; nothing is ink.
    let Some(split) = split else {
        return 0;
    };
    let mode = |levels: std::ops::Range<usize>| {
        levels
            .max_by_key(|&l| (histogram[l], std::cmp::Reverse(l)))
            .unwrap()
    };
    let ink = mode(0..split + 1);
    let paper = mode(split + 1..256);
    // iso = (ink + paper) / 2 = threshold + 0.5.
    ((ink + paper - 1) / 2) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn transparent_black_composites_onto_white_paper() {
        let source = image::GrayAlphaImage::from_fn(3, 1, |x, _| {
            image::LumaA([0, [0, 128, 255][x as usize]])
        });
        assert_eq!(
            glyph_luma(image::DynamicImage::ImageLumaA8(source)).as_raw(),
            &[255, 127, 0]
        );
    }

    #[test]
    fn bilevel_image_thresholds_at_the_midpoint() {
        let img = GrayImage::from_fn(40, 40, |x, _| {
            Luma([if x < 20 { 0 } else { 255 }])
        });
        assert_eq!(otsu_level(&img), 127);
        let img = GrayImage::from_fn(40, 40, |x, _| {
            Luma([if x < 10 { 20 } else { 220 }])
        });
        assert_eq!(otsu_level(&img), 119);
    }

    #[test]
    fn edge_pixels_do_not_move_the_threshold() {
        // One fractional edge column of a single gray level: Otsu's split
        // falls in a gap on one side of it, the edge level does not move.
        for gray in [60u8, 125, 200] {
            let img = GrayImage::from_fn(40, 40, |x, _| {
                Luma([match x {
                    0..20 => 0,
                    20 => gray,
                    _ => 255,
                }])
            });
            assert_eq!(otsu_level(&img), 127, "edge level {gray}");
        }
        // Low contrast: ink 40, paper 215, a blurred ramp between them.
        let img = GrayImage::from_fn(60, 20, |x, _| {
            Luma([(40 + (x.saturating_sub(20) * 25).min(175)) as u8])
        });
        assert_eq!(otsu_level(&img), 127);
    }
}
