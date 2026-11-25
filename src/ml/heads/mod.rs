// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Learned decision heads: tiny gradient-boosted tree ensembles replacing
//! hand-tuned thresholds at pipeline gates, trained offline (img2bez-data)
//! and exported as const arrays — deterministic, dependency-free tree-walks.
//! Each head is opt-in through trace options while under evaluation; behavior
//! is byte-identical with heads off.

mod corner_v1 {
    include!("corner_v1.rs");
}
mod site_v1 {
    include!("site_v1.rs");
}

use std::sync::atomic::{AtomicBool, Ordering};

static CORNER_DEFAULT: AtomicBool = AtomicBool::new(false);
static SITE_DEFAULT: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Head {
    Heuristic,
    Corner,
    Site,
}

impl Head {
    pub(crate) fn for_trace(config: &crate::TraceOptions) -> Self {
        if config
            .site_head
            .unwrap_or_else(|| SITE_DEFAULT.load(Ordering::Relaxed))
        {
            Self::Site
        } else if config
            .corner_head
            .unwrap_or_else(|| CORNER_DEFAULT.load(Ordering::Relaxed))
        {
            Self::Corner
        } else {
            Self::Heuristic
        }
    }
}

/// Set the process default for traces whose `TraceOptions::corner_head`
/// is unspecified. `None` restores the initial default (off).
#[doc(hidden)]
pub fn set_corner_head(enabled: Option<bool>) {
    CORNER_DEFAULT.store(enabled.unwrap_or(false), Ordering::Relaxed);
}

/// Raw ensemble score for a corner candidate; `>= 0.0` means corner.
/// Features (order fixed by the exporter): |central_deg|, |window_deg|,
/// conc, sigma, smear, cusp, shallow_flanked.
pub(crate) fn corner_score(features: &[f64; 7]) -> f64 {
    let mut score = corner_v1::PRIOR;
    for &root in corner_v1::ROOTS.iter() {
        let mut i = root as usize;
        loop {
            let (feat, thresh, left, right, value) = corner_v1::NODES[i];
            if feat < 0 {
                score += value;
                break;
            }
            i = if features[feat as usize] <= thresh {
                left as usize
            } else {
                right as usize
            };
        }
    }
    score
}

/// Set the process default for traces whose `TraceOptions::site_head`
/// is unspecified. `None` restores the initial default (off).
#[doc(hidden)]
pub fn set_site_head(enabled: Option<bool>) {
    SITE_DEFAULT.store(enabled.unwrap_or(false), Ordering::Relaxed);
}

/// Raw per-class scores for a curvature zone; take the argmax. Class
/// order: corner, corner2 (a designed corner PAIR: serif feet, flat
/// terminals), bracket, point, smooth. Features (exporter order):
/// n_cands, max|central|deg, max|window|deg, max_conc, span_px, sigma,
/// smear, any_cusp, any_shallow.
pub(crate) fn site_scores(features: &[f64; 9]) -> [f64; 5] {
    let walk = |roots: &[u32]| -> f64 {
        let mut sum = 0.0;
        for &root in roots {
            let mut i = root as usize;
            loop {
                let (feat, thresh, left, right, value) = site_v1::NODES[i];
                if feat < 0 {
                    sum += value;
                    break;
                }
                i = if features[feat as usize] <= thresh {
                    left as usize
                } else {
                    right as usize
                };
            }
        }
        sum
    };
    [
        site_v1::PRIORS[0] + walk(&site_v1::ROOTS_CORNER),
        site_v1::PRIORS[1] + walk(&site_v1::ROOTS_CORNER2),
        site_v1::PRIORS[2] + walk(&site_v1::ROOTS_BRACKET),
        site_v1::PRIORS[3] + walk(&site_v1::ROOTS_POINT),
        site_v1::PRIORS[4] + walk(&site_v1::ROOTS_SMOOTH),
    ]
}

#[cfg(test)]
mod tests {
    #[derive(serde::Deserialize)]
    struct Fixture<F, S> {
        features: Vec<F>,
        scores: Vec<S>,
    }

    /// Site-head golden parity: 5-class raw scores match sklearn's
    /// decision_function on the exported fixture.
    #[test]
    fn site_head_matches_sklearn() {
        let raw = include_str!("../../../tests/data/site_v1_parity.json");
        let fixture: Fixture<[f64; 9], [f64; 5]> =
            serde_json::from_str(raw).unwrap();
        assert!(!fixture.features.is_empty());
        assert_eq!(fixture.features.len(), fixture.scores.len());
        for (k, (features, want)) in
            fixture.features.iter().zip(&fixture.scores).enumerate()
        {
            let got = super::site_scores(features);
            for j in 0..5 {
                assert!(
                    (got[j] - want[j]).abs() < 1e-6,
                    "row {k} class {j}: got {}, want {}",
                    got[j],
                    want[j]
                );
            }
            let am = |v: &[f64]| {
                (0..5)
                    .max_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap())
                    .unwrap()
            };
            assert_eq!(am(&got), am(want), "row {k} argmax");
        }
    }

    /// Golden parity with the training-side sklearn model: identical
    /// decisions on the exported fixture, scores within float noise.
    #[test]
    fn corner_head_matches_sklearn() {
        let raw = include_str!("../../../tests/data/corner_v1_parity.json");
        let fixture: Fixture<[f64; 7], f64> =
            serde_json::from_str(raw).unwrap();
        assert!(!fixture.features.is_empty());
        assert_eq!(fixture.features.len(), fixture.scores.len());
        for (k, (features, expect)) in
            fixture.features.iter().zip(&fixture.scores).enumerate()
        {
            let got = super::corner_score(features);
            assert!(
                (got - expect).abs() < 1e-6,
                "row {k}: got {got}, expected {expect}"
            );
            assert_eq!(got >= 0.0, *expect >= 0.0, "row {k} decision");
        }
    }
}
