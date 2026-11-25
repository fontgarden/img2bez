// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Grayscale image loading and binarization threshold selection.

use std::path::Path;

use image::{GrayImage, ImageReader};

use crate::model::config::{ThresholdMethod, TraceOptions};
use crate::model::error::TraceError;

/// Load an image as raw (un-thresholded) grayscale.
pub fn load_luma(path: &Path) -> Result<GrayImage, TraceError> {
    Ok(ImageReader::open(path)?.decode()?.into_luma8())
}

/// Decode an image from memory as raw (un-thresholded) grayscale.
pub fn load_luma_bytes(bytes: &[u8]) -> Result<GrayImage, TraceError> {
    Ok(image::load_from_memory(bytes)?.into_luma8())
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

/// The Otsu threshold level of an 8-bit grayscale image: the level that
/// maximizes the between-class variance of the two pixel classes.
///
/// Every level in an empty gap of the histogram gives the same split, so
/// the variance has a plateau there. A bilevel image (only 0 and 255) is
/// one plateau from 0 to 254. The level returned is the middle of the
/// plateau: the tracer's iso-level `level + 0.5` then sits halfway between
/// the darkest and the lightest class, which puts the edge of a bilevel
/// image on the pixel boundary. The first level of the plateau (0 for a
/// bilevel image) would move every edge half a pixel into the ink.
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
    // First and last level of the plateau of the largest variance.
    let (mut best_first, mut best_last) = (0usize, 0usize);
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
            best_first = level;
            best_last = level;
        } else if count == 0 && best_last + 1 == level {
            // An empty level leaves the split, and the variance, unchanged.
            best_last = level;
        }
    }
    ((best_first + best_last) / 2) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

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
    fn anti_aliased_ramp_keeps_the_otsu_level() {
        // Every level occupied: no plateau, the plain Otsu maximum.
        let img = GrayImage::from_fn(256, 4, |x, _| Luma([x as u8]));
        assert_eq!(otsu_level(&img), 127);
    }
}
