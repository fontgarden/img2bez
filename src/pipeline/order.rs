// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Order-free structural decisions.
//!
//! A mirrored image reverses the sample order of a canonical contour (see
//! `vectorize::subpixel`), and a rotation keeps it. A structural choice
//! that depends on which candidate comes first in an array, or on the x
//! axis before the y axis, therefore changes under these transforms. The
//! helpers in this module decide by strength and geometry instead, so that
//! every pass that uses them gives a traced outline that is equivariant
//! under mirrors and rotations of the input image.

use std::cmp::Ordering;

/// Relative difference under which two strengths count as equal. It only
/// absorbs floating-point summation noise (a reversed contour smooths and
/// sums the same samples in the other order); it is not a tuning value.
const STRENGTH_TIE_REL: f64 = 1e-9;

/// Order two candidates of a structural choice: the larger `strength`
/// wins; equal strengths are decided by geometry (the point farther from
/// `center`, then the coordinates), never by array index.
pub(crate) fn cmp_by_strength(
    (sa, pa): (f64, (f64, f64)),
    (sb, pb): (f64, (f64, f64)),
    center: (f64, f64),
) -> Ordering {
    let tie = |a: f64, b: f64| {
        (a - b).abs() <= STRENGTH_TIE_REL * a.abs().max(b.abs()).max(1e-12)
    };
    if !tie(sa, sb) {
        return sa.total_cmp(&sb);
    }
    let r = |p: (f64, f64)| (p.0 - center.0).hypot(p.1 - center.1);
    let (ra, rb) = (r(pa), r(pb));
    if !tie(ra, rb) {
        return ra.total_cmp(&rb);
    }
    pa.0.total_cmp(&pb.0).then(pa.1.total_cmp(&pb.1))
}

/// Mean of the points: the center for [`cmp_by_strength`]. On uniform
/// arc-length samples it is a property of the shape, not of the start.
pub(crate) fn point_center(points: &[(f64, f64)]) -> (f64, f64) {
    let n = points.len().max(1) as f64;
    let (sx, sy) = points
        .iter()
        .fold((0.0, 0.0), |(x, y), p| (x + p.0, y + p.1));
    (sx / n, sy / n)
}

/// Group sorted sample indices on a ring of `n` samples into clusters
/// whose neighbors lie at most `gap` samples apart, including across the
/// seam at sample 0. The clusters do not depend on where the ring starts;
/// a cluster across the seam lists its members in ring order.
pub(crate) fn cyclic_clusters(
    sorted: &[usize],
    n: usize,
    gap: usize,
) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = Vec::new();
    for &i in sorted {
        match out.last_mut() {
            Some(c) if i - c[c.len() - 1] <= gap => c.push(i),
            _ => out.push(vec![i]),
        }
    }
    if out.len() >= 2 {
        let first = out[0][0];
        let last = *out[out.len() - 1].last().unwrap();
        if (first + n - last) % n <= gap {
            let head = out.remove(0);
            out.last_mut().unwrap().extend(head);
        }
    }
    out
}

/// Apply joint-removing edits to a closed contour best-first until none
/// qualifies. `joints(c)` lists the joint positions (joint `i` starts
/// segment `i`); `evaluate(c, i)` scores the edit at joint `i`, where a
/// lower score is a better edit and `None` means the joint does not
/// qualify. Each round applies the best edit of the whole contour (equal
/// scores decided by the joint position) and evaluates again, so the result
/// does not depend on which joint a scan meets first. The loop stops below
/// `min_joints` joints, or when an edit removes no joint.
pub(crate) fn reduce_best_first<C, T>(
    mut contour: C,
    min_joints: usize,
    joints: impl Fn(&C) -> Vec<(f64, f64)>,
    mut evaluate: impl FnMut(&C, usize) -> Option<(f64, T)>,
    mut apply: impl FnMut(&mut C, usize, T),
) -> C {
    loop {
        let positions = joints(&contour);
        let n = positions.len();
        if n < min_joints {
            return contour;
        }
        let center = point_center(&positions);
        let mut best: Option<(usize, f64, T)> = None;
        for i in 0..n {
            let Some((score, edit)) = evaluate(&contour, i) else {
                continue;
            };
            let better = best.as_ref().is_none_or(|&(b, bs, _)| {
                cmp_by_strength(
                    (-score, positions[i]),
                    (-bs, positions[b]),
                    center,
                )
                .is_gt()
            });
            if better {
                best = Some((i, score, edit));
            }
        }
        let Some((i, _, edit)) = best else {
            return contour;
        };
        apply(&mut contour, i, edit);
        if joints(&contour).len() >= n {
            return contour;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clusters_join_across_the_seam() {
        let c = cyclic_clusters(&[0, 2, 50, 97, 99], 100, 3);
        assert_eq!(c, vec![vec![50], vec![97, 99, 0, 2]]);
    }

    #[test]
    fn equal_strengths_are_decided_by_geometry_not_order() {
        let center = (0.0, 0.0);
        let near = (1.0, (1.0, 0.0));
        let far = (1.0, (3.0, 0.0));
        assert_eq!(cmp_by_strength(far, near, center), Ordering::Greater);
        assert_eq!(cmp_by_strength(near, far, center), Ordering::Less);
    }

    #[test]
    fn best_first_reduction_does_not_depend_on_scan_order() {
        // Values on a ring; the edit at joint i replaces element i and its
        // predecessor by their mean when they lie within 1, scored by the
        // difference. A first-come scan merges (0, 0.6) first on the
        // forward ring and (0.6, 1.0) first on the reversed one.
        let ring = vec![0.0, 0.6, 1.0, 5.0, 5.5, 5.9, 9.0];
        let reduce = |v: Vec<f64>| {
            reduce_best_first(
                v,
                3,
                |v: &Vec<f64>| v.iter().map(|&x| (x, 0.0)).collect(),
                |v: &Vec<f64>, i| {
                    let p = (i + v.len() - 1) % v.len();
                    let d = (v[i] - v[p]).abs();
                    (d <= 1.0).then_some((d, ()))
                },
                |v: &mut Vec<f64>, i, ()| {
                    let p = (i + v.len() - 1) % v.len();
                    v[p] = 0.5 * (v[p] + v[i]);
                    v.remove(i);
                },
            )
        };
        let mut forward = reduce(ring.clone());
        let mut reversed = reduce(ring.into_iter().rev().collect());
        forward.sort_by(f64::total_cmp);
        reversed.sort_by(f64::total_cmp);
        assert_eq!(forward, reversed);
    }
}
