# Known problems / future work

The current map of where traced output still falls short of a designer's
outline, in rough priority order. Each item is measured, not speculative.

## Tracer geometry

* **A corner without clear sections on both sides keeps the raster
  rounding.** The tracer reconstructs each corner from its two adjacent
  sections, outside the rounding zone of the corner (`fit::reconstruct`).
  A serif tip or a short edge between two corners has no stretch outside
  the zone. Its corners then take the boundary vertex, which is inside
  the true corner by the raster rounding. In `tests/corner_accuracy.rs`
  the mean corner error is 0.03 to 0.13 px for shapes of 300 px and
  more. It is 0.21 px for a 150 px shape with a blur of 2 px, where an
  acute tip stays 2.4 px short.
* **A drawn round smaller than the edge softness becomes a sharp
  corner.** The raster moves a right-angle corner by 0.8 times the edge
  softness. A round that leaves the same gap is not different from that
  corner in the image. On a crisp 1000 px render (softness 0.6 px) the
  limit is a radius of about 2 px. On a scan with a softness of 4 px it
  is about 9 px, so the soft corners of a rounded design (Fraunces with
  the SOFT axis at 100) come out sharp there.
* **Gentle optical bowing gets flattened.** A barely-curved edge (the
  nearly-flat outside of a B or D bowl) reads as a straight line at
  working resolutions when its chord stays near an axis, so the designed
  curve becomes a line. The axial-tangent veto in `cleanup::straighten`
  protects brackets whose neighbor confirms the tangent, but near-axial
  chords don't qualify.
* **Long shallow diagonals over-segment.** The strokes of w/v/x/y can
  keep a spurious mid-diagonal smooth point where references draw one
  line (or one designed bowed midpoint). Related: the site head's
  `point` class (designed on-curve points on diagonals and spines) is
  under-trained — only a few hundred labels corpus-wide — so those zones
  currently fall back to the procedural gate.
* **Tiny cubics cannot hold G1 in integer coordinates.** A ~17-unit
  cubic with ~6-unit handles rounds to a few degrees of tangent
  mismatch at `--grid 2`; exact at `--grid 0`. Cosmetic, known class.

## Master sets

* **Joint master output skips cleanup.** `trace_masters` returns the joint
  fit directly. The `grid`, `structure_grid`, `mode`, `chamfer_size`, and
  `cleanup_max_deviation` options apply only on the fallback path, so
  joint outlines have points off the grid.
* **Contours pair across masters by area rank.** When two counters swap
  area rank between weights (possible in B, 8, g), the pairing is wrong
  and the report still reads `compatible`. Pairing by position is the fix.

## Cleanup

* **Grid snap can produce coincident points.** A feature narrower than
  one grid step (a 2.5 px hairline at `--grid 8`) snaps both sides to the
  same coordinate, and no pass removes the duplicate points.
* **Grid snap does not move handles with their anchor.** The tangent
  break at smooth joins grows with the grid: 1.2 degrees at `--grid 2`,
  10.8 degrees at `--grid 8`.
* **`cleanup_max_deviation` accepts passes one at a time.** A budget
  below about `grid / 1.4` rejects the grid snap but can accept the handle
  rounding that follows, so anchors stay off the grid without a report.
* **Chamfer points are off the grid.** Chamfering runs after the grid
  snap and does not snap the bevel endpoints.
* **The structure depends on contour direction and start.** Mirroring an
  image changes the on-curve count in about a quarter of random blob
  shapes. The corner non-maximum suppression and the bracket-zone merge
  are the known direction-dependent steps.

## Placement

* **`SourceBox::Canvas` and `SourceBox::Custom` ignore the box position.**
  `trace_place` puts the bottom of the ink on the bottom of the target
  band for every source box. Only the box height is used.

## Learned components (opt-in)

* **Head features are not resolution-invariant.** The site head's
  span/sigma features are raw pixels, so a model trained at one render
  size misjudges the same feature at another (chamfer pairs collapse
  below ~800 px). A crop-height normalization made it worse (crop noise
  beats resolution bias — a documented negative result); the real fix
  is a pixels-per-em estimate at trace time.
* **Point budget is a whole-contour decision.** A learned keep/merge
  head for redundant points is not viable on local features: the tracer
  keeps ~89% of candidate points at sites where reference designers
  keep ~27%, but a local classifier trained on that signal degenerates
  to merge-everything. Needs sequence-level modeling with segment-level
  labels.

## Harness

* The reference UFO is a link to a font that changes. The baseline of
  2026-11-23 was recorded against Virtua Grotesk Regular at commit
  `f7b37c757`. When the reference font changes, record a new baseline.
* The structural gate's baseline (`eval-harness/baselines/current.tsv`)
  must be re-baselined whenever the default pipeline or the harness
  renderer changes; a stale baseline reads as phantom regressions.
* The gate renders at reduced resolution, so learned-head A/B results
  there can differ from full-resolution behavior; check both (the
  `structure-compare` tool traces at full size).
