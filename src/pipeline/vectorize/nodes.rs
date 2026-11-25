// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Node and span identity, and the structure ledger.
//!
//! Every on-curve point (node) of a contour has a [`Node`] record: a
//! serial number that is unique in the contour, the kind it had when it
//! was made, and its origin. The plan splits get their records in
//! section fitting (`fit::fit_sections`). The [`super::driver::PassDriver`]
//! of the contour carries the records through every accepted pass (fit,
//! refine and cleanup), with the segment alignment of the pass
//! ([`super::driver`] `Diff`):
//!
//! - a segment that did not change keeps the nodes at its ends;
//! - a run of changed segments with the same segment count before and
//!   after the pass keeps its nodes by position; a node that changed its
//!   position becomes [`Origin::Moved`];
//! - in a run that changes the segment count, the inner nodes before the
//!   pass are removed and the inner nodes after the pass are new
//!   ([`Origin::InsertedBy`]).
//!
//! The span between node `i` and node `i + 1` is segment `i`; its model
//! (line or curve) is the `is_line` tag of the segment.
//!
//! The driver also records, for every pass, the structure edits that the
//! pass made: nodes added, removed and moved, and line-to-curve and
//! curve-to-line changes of spans. `IMG2BEZ_DEBUG_STRUCTURE=1` reports
//! this ledger: one line per pass and contour with edits to stderr and,
//! when `IMG2BEZ_LOG_DECISIONS` is set, one `structure_ledger` JSONL
//! record per contour. The ledger only reads geometry: output is
//! identical with and without it.

use std::sync::OnceLock;

use super::fit::SplitKind;

/// True when `IMG2BEZ_DEBUG_STRUCTURE` is set to a value other than `0`.
/// Read once per process.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("IMG2BEZ_DEBUG_STRUCTURE")
            .is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// Serial number of a node, unique within its contour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct NodeId(pub(crate) u32);

/// The kind of a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NodeKind {
    Corner,
    Tangent,
    ExtremumX,
    ExtremumY,
    Inflection,
    FitterJoint,
    /// A node of a contour that has no structure plan.
    Unplanned,
    /// A node that a cleanup pass added (cleanup passes give no kind).
    Unclassified,
}

impl From<SplitKind> for NodeKind {
    fn from(kind: SplitKind) -> Self {
        match kind {
            SplitKind::Corner => Self::Corner,
            SplitKind::Tangent => Self::Tangent,
            SplitKind::ExtremumX => Self::ExtremumX,
            SplitKind::ExtremumY => Self::ExtremumY,
            SplitKind::Inflection => Self::Inflection,
            SplitKind::FitterJoint => Self::FitterJoint,
        }
    }
}

impl NodeKind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Corner => "corner",
            Self::Tangent => "tangent",
            Self::ExtremumX => "extremum_x",
            Self::ExtremumY => "extremum_y",
            Self::Inflection => "inflection",
            Self::FitterJoint => "fitter_joint",
            Self::Unplanned => "unplanned",
            Self::Unclassified => "unclassified",
        }
    }
}

/// Where a node comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Origin {
    /// A split of the structure plan.
    Selected,
    /// Added by the named pass (or by section fitting, `fit_sections`).
    InsertedBy(&'static str),
    /// Moved by the named pass (the last pass that moved it).
    Moved { by: &'static str },
    /// A node of a contour that has no structure plan.
    Unplanned,
}

/// The identity record of one node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Node {
    pub(crate) id: NodeId,
    /// The kind when the node was made.
    pub(crate) kind: NodeKind,
    pub(crate) origin: Origin,
}

impl Node {
    /// The node of plan split number `serial`.
    pub(super) fn selected(serial: u32, kind: SplitKind) -> Self {
        Self {
            id: NodeId(serial),
            kind: kind.into(),
            origin: Origin::Selected,
        }
    }

    pub(crate) fn inserted(
        serial: u32,
        kind: NodeKind,
        by: &'static str,
    ) -> Self {
        Self {
            id: NodeId(serial),
            kind,
            origin: Origin::InsertedBy(by),
        }
    }

    pub(crate) fn unplanned(serial: u32) -> Self {
        Self {
            id: NodeId(serial),
            kind: NodeKind::Unplanned,
            origin: Origin::Unplanned,
        }
    }
}

/// The nodes of plan splits of the given kinds, numbered from 0.
#[cfg(test)]
pub(super) fn selected_nodes(kinds: &[SplitKind]) -> Vec<Node> {
    (0..kinds.len() as u32)
        .zip(kinds)
        .map(|(i, &k)| Node::selected(i, k))
        .collect()
}

/// `count` unplanned nodes, numbered from 0.
pub(crate) fn unplanned_nodes(count: usize) -> Vec<Node> {
    (0..count as u32).map(Node::unplanned).collect()
}

/// The per-segment tags of one contour: segment `i` starts at node `i`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ContourTags {
    /// Kind of the joint at the start of every segment.
    pub(crate) joint_kind: Vec<NodeKind>,
    pub(crate) is_line: Vec<bool>,
    pub(crate) node: Vec<Node>,
}

impl ContourTags {
    /// Tags for a contour without a structure plan.
    pub(crate) fn unplanned(is_line: Vec<bool>) -> Self {
        let n = is_line.len();
        Self {
            joint_kind: vec![NodeKind::Unplanned; n],
            is_line,
            node: unplanned_nodes(n),
        }
    }
}

/// The structure edits of one pass on one contour.
#[derive(Debug, Clone, Default)]
pub(crate) struct PassEdits {
    pub(crate) pass: &'static str,
    /// Kinds of the nodes the pass added.
    pub(crate) inserted: Vec<NodeKind>,
    /// Kinds of the nodes the pass removed.
    pub(crate) removed: Vec<NodeKind>,
    /// Kind and distance (source px) of every node the pass moved.
    pub(crate) moved: Vec<(NodeKind, f64)>,
    /// Kinds of the start and end node of every span that became a curve.
    pub(crate) line_to_curve: Vec<(NodeKind, NodeKind)>,
    /// Kinds of the start and end node of every span that became a line.
    pub(crate) curve_to_line: Vec<(NodeKind, NodeKind)>,
    /// Nodes whose joint kind the pass changed (fit and refine passes).
    pub(crate) retyped: Vec<(NodeKind, NodeKind)>,
    /// Spans before the pass that it replaced, as [curves, lines].
    pub(crate) spans_removed: [usize; 2],
    /// Spans after the pass that replace other spans, as [curves, lines].
    pub(crate) spans_added: [usize; 2],
    /// The outline after the pass is not one closed contour of lines and
    /// cubics: node identity stops here.
    pub(crate) lost: bool,
}

impl PassEdits {
    pub(crate) fn is_empty(&self) -> bool {
        self.inserted.is_empty()
            && self.removed.is_empty()
            && self.moved.is_empty()
            && self.line_to_curve.is_empty()
            && self.curve_to_line.is_empty()
            && self.retyped.is_empty()
            && self.spans_removed == [0, 0]
            && self.spans_added == [0, 0]
            && !self.lost
    }

    fn json(&self) -> String {
        let kinds = |v: &[NodeKind]| {
            v.iter()
                .map(|k| format!("\"{}\"", k.name()))
                .collect::<Vec<_>>()
                .join(",")
        };
        let pairs = |v: &[(NodeKind, NodeKind)]| {
            v.iter()
                .map(|(a, b)| format!("[\"{}\",\"{}\"]", a.name(), b.name()))
                .collect::<Vec<_>>()
                .join(",")
        };
        let moved = self
            .moved
            .iter()
            .map(|(k, d)| format!("[\"{}\",{:.4}]", k.name(), d))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"pass\":\"{}\",\"inserted\":[{}],\"removed\":[{}],\
             \"moved\":[{}],\"line_to_curve\":[{}],\"curve_to_line\":[{}],\
             \"retyped\":[{}],\"spans_removed\":{{\"curve\":{},\"line\":{}}},\
             \"spans_added\":{{\"curve\":{},\"line\":{}}},\"lost\":{}}}",
            self.pass,
            kinds(&self.inserted),
            kinds(&self.removed),
            moved,
            pairs(&self.line_to_curve),
            pairs(&self.curve_to_line),
            pairs(&self.retyped),
            self.spans_removed[0],
            self.spans_removed[1],
            self.spans_added[0],
            self.spans_added[1],
            self.lost,
        )
    }
}

/// The structure ledger of one contour.
#[derive(Debug, Clone, Default)]
pub(crate) struct StructureLedger {
    /// Nodes when the contour entered the passes, by kind.
    pub(crate) entry: Vec<NodeKind>,
    /// Passes with at least one edit, in order.
    pub(crate) passes: Vec<PassEdits>,
}

/// Report the structure ledgers of a glyph (see the module docs).
pub(crate) fn emit(ledgers: &[&StructureLedger]) {
    if !enabled() {
        return;
    }
    let tag = std::env::var("IMG2BEZ_LOG_TAG").unwrap_or_default();
    let jsonl = crate::ml::mldata::enabled();
    for (ci, l) in ledgers.iter().enumerate() {
        for p in &l.passes {
            let far = p.moved.iter().filter(|(_, d)| *d > 1.0).count();
            eprintln!(
                "  structure {tag} contour={ci} pass={} inserted={} \
                 removed={} moved={} moved_over_1px={far} line_to_curve={} \
                 curve_to_line={} retyped={} spans_removed={}c+{}l \
                 spans_added={}c+{}l{}",
                p.pass,
                p.inserted.len(),
                p.removed.len(),
                p.moved.len(),
                p.line_to_curve.len(),
                p.curve_to_line.len(),
                p.retyped.len(),
                p.spans_removed[0],
                p.spans_removed[1],
                p.spans_added[0],
                p.spans_added[1],
                if p.lost { " lost" } else { "" },
            );
        }
        if jsonl {
            let entry = l
                .entry
                .iter()
                .map(|k| format!("\"{}\"", k.name()))
                .collect::<Vec<_>>()
                .join(",");
            let passes = l
                .passes
                .iter()
                .map(PassEdits::json)
                .collect::<Vec<_>>()
                .join(",");
            crate::ml::mldata::log_json(
                "structure_ledger",
                &format!(
                    "\"contour\":{ci},\"entry\":[{entry}],\"passes\":[{passes}]"
                ),
            );
        }
    }
}
