// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Recover a short flat whose interior does not span two resampled intervals.
//! Integrating coverage across each flank gives its mean edge coordinate
//! in a pixel row. Extrapolate those edges to the tip and compare the pixel
//! coverage of a truncation with a point and tangent circular fillets.

use super::{ContourPlan, FittedContour, SplitKind};
use crate::pipeline::vectorize::nodes::{ContourTags, NodeId};
use crate::pipeline::vectorize::refine::RasterTarget;
use kurbo::{Point, Vec2};

#[derive(Clone, Copy)]
struct Flank {
    /// Lateral coordinate at the outer boundary of the first ink row.
    x: f64,
    slope: f64,
}

impl Flank {
    fn at(self, y: f64) -> f64 {
        self.x + y * self.slope
    }
}

/// Pixel-space correction to a fitted corner. The two neighboring anchors
/// identify the flanks after winding normalization and simplification.
/// Each end stores a measured anchor and the inward flank direction.
pub(in crate::pipeline::vectorize) struct Cap {
    pub(in crate::pipeline::vectorize) joint: NodeId,
    pub(in crate::pipeline::vectorize) neighbors: [NodeId; 2],
    pub(in crate::pipeline::vectorize) curve_handles: Option<[Point; 2]>,
    pub(in crate::pipeline::vectorize) raster: RasterTarget,
    pub(in crate::pipeline::vectorize) ends: [(Point, Vec2); 2],
}

/// The two-curve fit precedes grid fitting. A mixed flank is scored after
/// cleanup so a correction at the tip cannot move a remote curve handle.
#[derive(Clone, Copy)]
pub(crate) enum CapPass {
    Curved,
    Mixed { grid: f64, structure_grid: f64 },
}

impl CapPass {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Curved => "recover_short_caps",
            Self::Mixed { .. } => "recover_mixed_caps",
        }
    }
}

impl Cap {
    /// Font-space anchors and corner-side handles for the surviving flanks.
    pub(in crate::pipeline::vectorize) fn correction(
        &self,
        pass: CapPass,
        order: [usize; 2],
        segments: &[[Point; 4]],
        lines: &[bool],
        i: usize,
        units_per_px: f64,
    ) -> Option<[(Point, Point); 2]> {
        let prev = (i + segments.len() - 1) % segments.len();
        let scale = |p: Point| (p.to_vec2() * units_per_px).to_point();
        let mut ends = order.map(|j| self.ends[j]);
        let handles = match pass {
            CapPass::Curved if !lines[prev] && !lines[i] => {
                let handles = self.curve_handles?;
                order.map(|j| handles[j])
            }
            CapPass::Mixed {
                grid,
                structure_grid,
            } if lines[i] != lines[prev] => {
                let pixel = |p: Point| (p.to_vec2() / units_per_px).to_point();
                let direction = ends[1].0 - ends[0].0;
                for (anchor, _) in &mut ends {
                    *anchor =
                        pixel(crate::pipeline::cleanup::snap::grid_point(
                            scale(*anchor),
                            grid,
                            structure_grid,
                        ));
                }
                if (ends[1].0 - ends[0].0).dot(direction) <= 0. {
                    return None;
                }
                let segments: Vec<_> =
                    segments.iter().map(|s| s.map(pixel)).collect();
                let normal = Vec2::new(-direction.y, direction.x).normalize();
                let ((end, tangent), far) = if lines[prev] {
                    (ends[0], segments[prev][0])
                } else {
                    (ends[1], segments[i][3])
                };
                // Require the straight flank to continue inward through the
                // three interior rows that support the coverage measurement.
                if (far - end).dot(normal) * tangent.dot(normal).signum() < 3. {
                    return None;
                }
                crate::pipeline::vectorize::refine::cap_handles(
                    &segments,
                    lines,
                    prev,
                    i,
                    ends,
                    &self.raster,
                )?
            }
            _ => return None,
        };
        Some([
            (scale(ends[0].0), scale(handles[0])),
            (scale(ends[1].0), scale(handles[1])),
        ])
    }
}

pub(super) fn detect(
    contour: &FittedContour,
    plan: &ContourPlan,
    tags: &ContourTags,
    raster: &RasterTarget,
) -> Vec<Cap> {
    let mut caps = Vec::new();
    for (serial, split) in plan.splits.iter().enumerate() {
        if split.kind != SplitKind::Corner {
            continue;
        }
        let joint_id = NodeId(serial as u32);
        let Some(i) = tags.node.iter().position(|n| n.id == joint_id) else {
            continue;
        };
        let prev = (i + contour.segs.len() - 1) % contour.segs.len();
        if contour.is_line[prev] && contour.is_line[i] {
            continue;
        }
        let Some(ends @ [(a, flank_a), (b, flank_b)]) =
            coverage_cap(&plan.boundary, split.idx, raster)
        else {
            continue;
        };
        let joint = contour.segs[i][0];
        let control_a = contour.segs[prev][2];
        let control_b = contour.segs[i][1];
        // Keep both flank identities and their traversal direction. The
        // cap can move a tip by at most three source pixels.
        if a.distance(joint).max(b.distance(joint)) > 3.
            || (control_a - joint).dot(flank_a) <= 0.
            || (control_b - joint).dot(flank_b) <= 0.
            || (control_a - control_b).dot(a - b) <= 0.
        {
            continue;
        }
        let curve_handles = if !contour.is_line[prev]
            && !contour.is_line[i]
            && !plan
                .line_sections
                .iter()
                .any(|&(a, b)| a == split.idx || b == split.idx)
        {
            crate::pipeline::vectorize::refine::cap_handles(
                &contour.segs,
                &contour.is_line,
                prev,
                i,
                ends,
                raster,
            )
        } else {
            None
        };
        caps.push(Cap {
            joint: joint_id,
            neighbors: [
                tags.node[prev].id,
                tags.node[(i + 1) % tags.node.len()].id,
            ],
            curve_handles,
            raster: raster.clone(),
            ends,
        });
    }
    caps
}

fn coverage_cap(
    ring: &[(f64, f64)],
    corner: usize,
    raster: &RasterTarget,
) -> Option<[(Point, Vec2); 2]> {
    if ring.len() < 32 {
        return None;
    }
    let idx = |d: isize| {
        (corner as isize + d).rem_euclid(ring.len() as isize) as usize
    };
    for swap in [false, true] {
        let xy = |d| {
            let (x, y) = ring[idx(d)];
            if swap { (y, x) } else { (x, y) }
        };
        let (cx, cy) = xy(0);
        let direction = (xy(6).1 - cy).signum();
        if [-6, 6].iter().any(|&d| (xy(d).1 - cy) * direction < 2.5) {
            continue;
        }
        let world = |x, y| {
            if swap {
                Vec2::new(y * direction, x)
            } else {
                Vec2::new(x, y * direction)
            }
        };
        let observed = |x: i32, y: i32| {
            let p = world(x as f64 + 0.5, y as f64 + 0.5);
            raster.coverage(p.x, p.y)
        };
        let mid = cx.floor() as i32;
        let first = (cy * direction).floor() as i32;
        let corners = [
            world((mid - 9) as f64 + 0.5, (first - 3) as f64 + 0.5),
            world((mid + 9) as f64 + 0.5, (first + 4) as f64 + 0.5),
        ];
        if corners
            .iter()
            .any(|p| !raster.contains_pixel_center(p.to_point()))
        {
            continue;
        }
        // The first partially covered row may lie above the iso-crossing.
        let Some(top) = (first - 2..=first + 1)
            .find(|&y| (mid - 2..=mid + 2).any(|x| observed(x, y) > 0.02))
        else {
            continue;
        };
        let Some((left, right, level)) = measure(mid, top, &observed) else {
            continue;
        };
        let depth = top as f64 + level;
        let left_pt = world(left.at(level), depth);
        let right_pt = world(right.at(level), depth);
        let pair = [
            (left_pt.to_point(), world(left.slope, 1.).normalize()),
            (right_pt.to_point(), world(right.slope, 1.).normalize()),
        ];
        return Some(if xy(5).0 > xy(-5).0 {
            pair
        } else {
            [pair[1], pair[0]]
        });
    }
    None
}

fn measure(
    mid: i32,
    top: i32,
    observed: &impl Fn(i32, i32) -> f64,
) -> Option<(Flank, Flank, f64)> {
    // Three rows strictly inside the tip. Require solid ink between two
    // resolved edges and clear pixels at both sides of the crop.
    let mut edges = [[0.; 2]; 3];
    for (k, e) in edges.iter_mut().enumerate() {
        let y = top + k as i32 + 1;
        let lo = mid - 9;
        let hi = mid + 9;
        let pivot = (mid - 3..=mid + 3).find(|&x| observed(x, y) > 0.998)?;
        if observed(lo, y) > 0. || observed(hi, y) > 0. {
            return None;
        }
        e[0] = pivot as f64 - (lo..pivot).map(|x| observed(x, y)).sum::<f64>();
        e[1] = pivot as f64 + (pivot..=hi).map(|x| observed(x, y)).sum::<f64>();
    }
    let flank = |j: usize| {
        let slope = (edges[2][j] - edges[0][j]) * 0.5;
        Flank {
            x: (edges[0][j] + edges[1][j] + edges[2][j]) / 3. - 2.5 * slope,
            slope,
        }
    };
    let (l, r) = (flank(0), flank(1));
    if l.slope.abs() > 1. || r.slope.abs() > 1. || r.slope - l.slope < 0.12 {
        return None;
    }
    // Score the empty row above the tip and the first two ink rows.
    // Integrate horizontal intersections exactly, using 32 subrows for
    // the vertical box filter. The error is summed squared coverage.
    let loss = |bounds: &dyn Fn(f64) -> Option<(f64, f64)>| {
        let mut sum = 0.;
        for y in -1..2 {
            let mut coverage = [0.; 15];
            for k in 0..32 {
                let z = y as f64 + (k as f64 + 0.5) / 32.;
                if let Some((a, b)) = bounds(z) {
                    for (j, c) in coverage.iter_mut().enumerate() {
                        let x = (mid - 7 + j as i32) as f64;
                        *c += (b.min(x + 1.) - a.max(x)).max(0.) / 32.;
                    }
                }
            }
            for (j, c) in coverage.iter().enumerate() {
                sum += (c - observed(mid - 7 + j as i32, top + y)).powi(2);
            }
        }
        sum
    };
    let (level, flat) = (0..=32)
        .map(|k| {
            let y = k as f64 / 32.;
            (y, loss(&|z| (z >= y).then(|| (l.at(z), r.at(z)))))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    let width = r.at(level) - l.at(level);
    // At least two pixels should resolve part of the feature. Wider
    // flats belong to the existing plateau and run detectors. A poor
    // absolute fit rejects scans and other non-box-filtered edges.
    if !(1.65..=3.75).contains(&width) || flat > 0.09 {
        return None;
    }
    // Require a gain over both alternatives by a factor of two and at
    // least two squared 1/16-coverage steps. This is an uncertainty
    // floor for the comparison, independent of the input rasterizer.
    let ambiguous = |score| score < flat * 2. + 2. / 256.;
    if ambiguous(loss(&|z| Some((l.at(z), r.at(z))))) {
        return None;
    }
    // The center of an inscribed circle is at signed perpendicular
    // distance r from both flank lines. Search radius via the center's
    // topmost depth.
    let vertex = (l.x - r.x) / (r.slope - l.slope);
    let ln = l.slope.hypot(1.);
    let rn = r.slope.hypot(1.);
    let rise = (ln + rn) / (r.slope - l.slope);
    for k in -8..=40 {
        let tip = k as f64 / 32.;
        let radius = ((tip - vertex) / (rise - 1.)).max(0.);
        let cy = vertex + rise * radius;
        let cx = l.at(cy) + ln * radius;
        let err = loss(&|z| {
            if z < cy - radius {
                return None;
            }
            let half = (radius * radius - (z - cy).powi(2)).max(0.).sqrt();
            let a = if z < cy + radius * l.slope / ln {
                cx - half
            } else {
                l.at(z)
            };
            let b = if z < cy - radius * r.slope / rn {
                cx + half
            } else {
                r.at(z)
            };
            Some((a, b))
        });
        if ambiguous(err) {
            return None;
        }
    }
    Some((l, r, level))
}

#[cfg(test)]
mod tests {
    use super::{coverage_cap, measure};
    use crate::pipeline::vectorize::refine::RasterTarget;
    use image::{GrayImage, Luma};

    const NARROW: [[u8; 7]; 4] = [
        [0, 0, 48, 127, 96, 0, 0],
        [0, 16, 223, 255, 255, 0, 0],
        [0, 128, 255, 255, 255, 64, 0],
        [48, 255, 255, 255, 255, 128, 0],
    ];
    fn sample<const W: usize>(rows: &[[u8; W]], x: i32, y: i32) -> f64 {
        rows.get(y as usize)
            .and_then(|r| r.get(x as usize))
            .map_or(0., |&v| f64::from(v) / 255.)
    }

    // Coverage of four rows of the small asymmetric C terminal. Keeping
    // only this crop makes the test independent of the upstream font.
    #[test]
    fn resolves_caps_at_two_and_three_pixels() {
        let wide = [
            [0, 0, 0, 207, 255, 255, 160, 0],
            [0, 0, 112, 255, 255, 255, 223, 0],
            [0, 16, 239, 255, 255, 255, 255, 32],
            [0, 175, 255, 255, 255, 255, 255, 96],
        ];
        let width = |cap: Option<(super::Flank, super::Flank, f64)>| {
            let (l, r, h) = cap.expect("flat tip");
            r.at(h) - l.at(h)
        };
        assert!(
            (width(measure(3, 0, &|x, y| sample(&NARROW, x, y))) - 2.1).abs()
                < 0.15
        );
        assert!(
            (width(measure(4, 0, &|x, y| sample(&wide, x, y))) - 3.).abs()
                < 0.15
        );
    }

    #[test]
    fn abstains_when_tip_row_is_ambiguous() {
        // The same flanks, with ink more concentrated in the center row
        // pixel. The broad-shouldered round is now a competitive fit.
        let mut rows = NARROW;
        rows[0] = [0, 0, 24, 160, 64, 0, 0];
        assert!(measure(3, 0, &|x, y| sample(&rows, x, y)).is_none());
    }

    #[test]
    fn needs_both_flanks_and_an_uncropped_observation_window() {
        for (center, offside, accept) in
            [(16, false, true), (7, false, false), (16, true, false)]
        {
            let img = GrayImage::from_fn(32, 24, |x, y| {
                let ink =
                    sample(&NARROW, x as i32 - center + 3, 23 - y as i32 - 10);
                Luma([(255. * (1. - ink)).round() as u8])
            });
            let target = RasterTarget::new(&img, false, 1.);
            let ring: Vec<_> = (-16isize..16)
                .map(|d| {
                    let depth = if offside {
                        d as f64
                    } else {
                        d.unsigned_abs() as f64
                    };
                    (center as f64 + 0.5 + d as f64 * 0.4, 10.5 + depth)
                })
                .collect();
            assert_eq!(coverage_cap(&ring, 16, &target).is_some(), accept);
        }
    }

    #[test]
    fn pointed_and_rounded_tips_stay_single() {
        // Clip a wedge with the circular fillet tangent to its flanks.
        // Vary the location of the apex within the pixel in both axes.
        for radius in [0., 0.75, 1.5, 2.5, 4.] {
            for (dx, dy) in [(0., 0.), (0.25, 0.75), (0.5, 0.25), (0.75, 0.5)] {
                let sample = |x: i32, y: i32| {
                    let mut n = 0;
                    for i in 0..16 {
                        let xx = (x as f64 + (i as f64 + 0.5) / 16.) - dx;
                        let slope: f64 = if xx < 0. { 1.6 } else { 3.5 };
                        let norm = slope.hypot(1.);
                        let tip = if xx.abs() < radius * slope / norm {
                            radius - (radius * radius - xx * xx).sqrt()
                        } else {
                            radius * (1. - norm) + xx.abs() * slope
                        };
                        for j in 0..16 {
                            n += i32::from(
                                y as f64 + (j as f64 + 0.5) / 16. - dy >= tip,
                            );
                        }
                    }
                    f64::from(n) / 256.
                };
                assert!(
                    measure(0, 0, &sample).is_none(),
                    "radius {radius} phase ({dx}, {dy})"
                );
            }
        }
    }
}
