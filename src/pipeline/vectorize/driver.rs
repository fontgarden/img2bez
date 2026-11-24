// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Pass driver: the one place where every geometry pass after section
//! fitting runs. A pass is a function from the outline of one contour to
//! a proposed outline. The driver knows the pass name and holds the state
//! before and after the pass, so it can record the source deviation of
//! every pass (see `super::oracle`).
//!
//! One [`PassDriver`] belongs to one contour. It runs the fit and refine
//! passes on the pixel-space [`FittedContour`] and then, through
//! [`run_paths`], the cleanup passes on the font-unit path.

use kurbo::BezPath;

use super::fit::{FittedContour, Split};
use super::oracle::ContourLedger;

/// Runs the post-fit passes of one contour.
pub(crate) struct PassDriver {
    /// Source deviation after every pass; present when recording.
    ledger: Option<ContourLedger>,
}

impl PassDriver {
    /// A driver for the contour whose raw iso-contour is `source` (pixel
    /// space). `units_per_px` is the font-unit size of one source pixel.
    /// With `record`, the driver keeps a deviation ledger.
    pub(crate) fn new(
        source: &[(f64, f64)],
        units_per_px: f64,
        record: bool,
    ) -> Self {
        Self {
            ledger: record.then(|| ContourLedger::new(source, units_per_px)),
        }
    }

    /// A driver without a source boundary: passes run as given.
    #[cfg(test)]
    pub(crate) fn unsourced() -> Self {
        Self { ledger: None }
    }

    /// Record the fit target (see [`ContourLedger::record_target`]).
    pub(super) fn target(&mut self, smoothed: &[(f64, f64)], splits: &[Split]) {
        if let Some(l) = self.ledger.as_mut() {
            l.record_target(smoothed, splits);
        }
    }

    /// Take `contour` as the state that enters the post-fit passes.
    /// `stage` names the step that produced it.
    pub(super) fn enter(
        &mut self,
        stage: &'static str,
        contour: &FittedContour,
    ) {
        if let Some(l) = self.ledger.as_mut() {
            l.record_fitted(stage, contour);
        }
    }

    /// [`Self::enter`] for a contour that skips the fit passes and is
    /// already a pixel-space path.
    pub(super) fn enter_path(&mut self, stage: &'static str, path: &BezPath) {
        if let Some(l) = self.ledger.as_mut() {
            l.record_path(stage, path, false);
        }
    }

    /// Run one pass on the pixel-space contour.
    pub(super) fn fitted(
        &mut self,
        pass: &'static str,
        contour: FittedContour,
        run: impl FnOnce(FittedContour) -> FittedContour,
    ) -> FittedContour {
        let proposal = run(contour);
        if let Some(l) = self.ledger.as_mut() {
            l.record_fitted(pass, &proposal);
        }
        proposal
    }

    /// The ledger, when the driver recorded one.
    pub(crate) fn into_ledger(self) -> Option<ContourLedger> {
        self.ledger
    }
}

/// Run one cleanup pass on the font-unit paths of a glyph. `run` maps all
/// paths to the proposed paths (same count and order). `drivers` holds one
/// driver per path, or is `None` when the paths have no source boundary.
pub(crate) fn run_paths(
    drivers: Option<&mut [PassDriver]>,
    pass: &'static str,
    paths: &[BezPath],
    run: impl FnOnce(&[BezPath]) -> Vec<BezPath>,
) -> Vec<BezPath> {
    let proposal = run(paths);
    if let Some(drivers) = drivers {
        for (driver, path) in drivers.iter_mut().zip(&proposal) {
            if let Some(l) = driver.ledger.as_mut() {
                l.record_path(pass, path, true);
            }
        }
    }
    proposal
}
