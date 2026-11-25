# Focused Structural Eval Harness Loop

This loop is for improving `img2bez` toward editable font outlines, not just
raster overlap. The current reference UFO is:

```text
eval-harness/reference.ufo -> <your local checkout of the reference UFO>
(an untracked symlink; point it at the hand-drawn UFO the gate scores against)
```

## Focus Glyphs

The first structural set lives in `eval-harness/focused_glyphs.txt`:

```text
ampersand a e s R O S n
```

These cover counters, bowls, curves, diagonals, straight stems, terminals, and
the `n` arch structure.

## Run

```sh
cd img2bez
./eval-harness/setup.sh
./eval-harness/run_structural_loop.sh
```

The loop uses the repo-local `./.venv-eval-harness` environment created by
`eval-harness/ensure_venv.sh`; it does not depend on user-specific `~/Py`
paths.

You can pass normal `img2bez` flags through:

```sh
./eval-harness/run_structural_loop.sh --accuracy 2
```

## Outputs

The loop writes:

- `eval-harness/work/structural_report.tsv`
- `eval-harness/work/structural_summary.txt`
- `eval-harness/work/structure_<glyph>.svg`
- the existing raster comparison images from `run_experiment.sh`

Set `RUN_LABEL=<name>` to archive reports, logs, and overlays in
`eval-harness/runs/<name>` so they survive later runs:

```sh
RUN_LABEL=baseline ./eval-harness/run_structural_loop.sh
RUN_LABEL=accuracy2 ./eval-harness/run_structural_loop.sh --accuracy 2
```

The SVG overlays draw the reference outline in green and traced outline in red.
On-curve points are marked in the same colors. This makes it easier to inspect
whether the tracer found the same editable structure as the reference UFO.

## Shareable Specimen Images

The composite stress gate also renders a 2048x2048 DrawBot specimen image for
visual review. It uses the repo-local venv and the
`eliheuer/drawbot-skia` fork from `eval-harness/requirements.txt`.

```sh
./eval-harness/render-specimen.sh
./eval-harness/render-specimen.sh --text aRE
./eval-harness/render-specimen.sh --chars "ش"
```

The specimen has two rows:

- input/reference: outline structure, rendered preview, red overlay
- output/trace: outline structure, rendered preview, red overlay

Edit `eval-harness/render_specimen.py` to refine the Swiss grid, typography,
colors, labels, and technical footer, then rerun the command above.

## Current Structural Goal

Improve `mean_structural_score` and the weakest glyphs without letting raster
IoU collapse. When a change improves the structural score but hurts IoU, inspect
the overlays before deciding whether to keep it.

The point-structure target follows the same practical drawing rules described
in OH no Type's "Drawing Vectors": use as few points as possible, place smooth
on-curve points at extrema, add inflection points where curves change direction,
keep handles horizontal or vertical wherever possible, and reserve clustered or
diagonal-handle points for true corners and terminals.

## Step-Through Process

1. Run the focused loop.
2. Open the weakest `structure_<glyph>.svg` overlay.
3. Compare the source GLIF to the traced GLIF.
4. Identify which stage is wrong:
   - lost extrema
   - false corner cluster
   - true straight span emitted as curves
   - noisy extra on-curves
   - bad H/V handle placement
5. Change one algorithm step.
6. Rerun the focused loop and compare `structural_summary.txt`.

For one-glyph inspection with split debug:

```sh
./eval-harness/inspect_glyph.sh s s-default
./eval-harness/inspect_glyph.sh s s-accuracy2 --accuracy 2
./eval-harness/inspect_glyph.sh n n-default
```

This writes a persistent folder under `eval-harness/inspect/<label>` with the
input PNG, traced UFO, split debug log, structural report, and overlay.

Compare archived runs:

```sh
python3 eval-harness/compare_structural_runs.py baseline accuracy2
```

The comparison report is the main gate for settings and algorithm changes. A
single glyph improvement is useful evidence, but the default should not change
unless the focused set improves without hiding a large regression in one of the
reference structures.

Run the focused structural gate:

```sh
python3 eval-harness/check_structural_gate.py transition050 \
  --require-improved ampersand:0.01 \
  --require-improved s:0.05 \
  --require-not-worse n \
  --require-not-worse O
```

This gate checks the focused reference set against the archived baseline. It
allows small tradeoffs, but requires the mean structural score to improve,
requires several glyphs to move forward, protects `n` and `O` from regression,
and makes the ampersand/`s` improvements explicit.

To test the current checkout instead of an existing archive:

```sh
RUN_LABEL=current-transition050 ./eval-harness/run_structural_gate.sh
```

This runs the focused loop, archives the current result under
`eval-harness/runs/<RUN_LABEL>`, then applies the focused structural gate to
that exact archive. The script uses `eval-harness/baselines/current.tsv` as the
regression baseline, so a candidate must be at least as good as the current
known-good structure. Use `compare_structural_runs.py` to inspect possible
improvements beyond that floor.

## Current Findings

> **Historical (pre sub-pixel-only).** The findings below were recorded
> while the legacy binary pipeline (`curve.rs`/`polygon.rs`) was still in
> the tree. That pipeline and its constants (`CURVATURE_TRANSITION_THRESHOLD`,
> `FALSE_CORNER_GENUINE_ALPHA`, …) have since been removed; the sub-pixel
> pipeline (`subpixel`/`fit`/`refine`) is now the only path. Kept as
> a record of past experiments — do not tune the named constants, they no
> longer exist.

- Baseline focused loop: mean IoU `93.77%`, mean vector score `0.824`,
  mean structural score `0.859`.
- Raising `CURVATURE_TRANSITION_THRESHOLD` from `0.37` to `0.50` is the first
  applied structural improvement. Focused mean IoU improves from `93.77%` to
  `94.70%`, mean vector score from `0.824` to `0.859`, and mean structural
  score from `0.859` to `0.893`. The strongest gains are `s`, `e`, `R`, and
  `ampersand`; `a` is the only focused glyph that regresses structurally.
- Raising `FALSE_CORNER_GENUINE_ALPHA` globally is not enough. `1.10` improves
  `s` relative to the original baseline but damages `ampersand`, `a`, `e`,
  `S`, and `n`. `1.00` passes the old gate but is still worse than the
  `transition050` checkpoint. Future work should use a narrower cluster rule,
  not a broader global alpha threshold.
- Raising `CURVATURE_TRANSITION_THRESHOLD` globally from `0.50` to `0.55`
  improves `S` and slightly improves `ampersand`, but regresses `a`, `R`, and
  `n`. A contour-complexity rule is safer: use `0.55` only for contours with at
  least 100 polygon vertices. This improves `S` from `0.850` to `0.878` while
  leaving the rest of the focused set unchanged against `transition050`.
- `extrema-deviation-guard` adds post-fit validation without changing trace
  parameters: meaningful cubic extrema are promoted to on-curve points, severe
  long-section cubic divergence is split/refit with bounded recursion, and
  nearly-straight fitted cubics are demoted back to lines. The focused gate
  passes with mean structural score `0.898` (from current `0.896`), improving
  `ampersand`, `a`, and `s` with no protected-glyph regressions.

## Pinned three-font comparison

Use this corpus to check whether a change helps across different drawing styles.
The manifest `font_corpus.json` pins the revisions and UFO paths. Place checkouts
of `eliheuer/virtua-grotesk`, `BlackFoundryCom/InriaFonts` (directory
`inriafonts`) and `eliheuer/blocksync` beside this repository, or pass their
parent directory with `--repo-root`. The runner reads the pinned Git objects, so
uncommitted font edits do not affect the results.

From the repository root, build both binaries and run a training comparison:

```sh
cargo build --release --locked
cargo build --release --locked --manifest-path eval-harness/render-glyph/Cargo.toml
python3 eval-harness/run_font_corpus.py --split train --out eval-harness/runs/train-default
python3 eval-harness/run_font_corpus.py --split train --out eval-harness/runs/train-accuracy2 -- --accuracy 2
python3 eval-harness/compare_structural_runs.py train-default train-accuracy2
.venv-eval-harness/bin/python eval-harness/research_proof.py eval-harness/runs/train-accuracy2
```

Use a fresh output directory for each run. For a code change, supply the
corresponding executable with `--binary`. Freeze the candidate before repeating
the comparison with `--split holdout`. Use `--split all` for a combined proof.
Each run saves its settings and binary hashes, per-glyph metrics, input rasters
and GLIFs. The HTML proof shows the source and traced control points at the same
scale. Raster IoU comes from the CLI, rounded to 0.1% per case. The structural
score includes point and segment counts, reference-point proximity, line mix
and horizontal/vertical handle alignment. Read the individual measures alongside
the score, particularly for italic outlines.

### Wide OFL corpus

`font_corpus_wide.json` adds eight families to the original three. Its 18
styles cover handwriting, display and text serifs, upright and slanted sans,
and a monospace. The manifest includes source URLs, exact Git revisions, and
the path to each license. Place each checkout under its manifest `repo` name.
The sources include working UFO masters and built instances, so compare
individual glyphs against their pinned source outlines.

```sh
python3 eval-harness/run_font_corpus.py \
  --manifest eval-harness/font_corpus_wide.json --split all \
  --binary /path/to/img2bez --out eval-harness/runs/wide-baseline
```

Use `--renderer` to compare builds of the rasterizer while keeping the tracer
fixed. The wide split adds A, C, H, g, h, and x as held-out glyphs. Blocksync
omits S and h because their outlines already appear as s and H.

The horizontal canvas correction was checked on all 286 cases with the same
tracer executable and default options. The previous canvas clipped the outline
bounds in 91 cases. All corrected rasters contained visible ink with clear
space on both horizontal edges. The mean raster IoU rose from 85.38% to 96.25%,
and the mean structural score rose from .8022 to .8321. There were 94 raster
IoU gains and 11 losses, alongside 81 structural gains and 11 losses.
Some working masters contain overlapping contours. Their structural scores
compare the original paths with the trace of the filled shape.

### First experiment, 2026-11-25

At tracer revision `3fe83ff`, some clean traces contained fewer straight
segments than their sources. We tried reducing the fit tolerance from the
default 4 to 2 at 700 px. Each font contributed seven training and three
held-out glyphs. Blocksync uses C on holdout because its lowercase s is drawn
with the uppercase S outline. The figures below are unweighted case means.

| Split | Font | Structure, default → 2 | Raster IoU, default → 2 |
| --- | --- | --- | --- |
| Train | Virtua Grotesk Regular | .9610 → .9558 | 98.90% → 99.03% |
| Train | Inria Serif Italic | .8773 → .8792 | 96.73% → 97.43% |
| Train | Blocksync Regular | .9062 → .9160 | 98.67% → 98.86% |
| Holdout | Virtua Grotesk Regular | .9702 → .9702 | 98.53% → 98.60% |
| Holdout | Inria Serif Italic | .8669 → .8628 | 96.50% → 96.73% |
| Holdout | Blocksync Regular | .8963 → .9223 | 98.63% → 98.80% |

Retain the default. The candidate improved the structural score on eight cases,
lowered it on eight and tied on fourteen. On training glyphs the total on-curve
count rose from 447 to 454 and the average handle-alignment score fell from
.925 to .909. The two held-out structural gains came from Blocksync C and v.
This experiment covers clean renders at one size. Future tuning against these
results needs fresh holdout outlines for an independent check.

### Inria Serif Italic ampersand terminal, 2026-11-25

The source has a diagonal from (622, 387) to (603, 471), three font units
beyond the 619-unit advance at its rightmost point. At 700 px the original
renderer cut the image at column 454. The contour planner saw a vertical
edge at the cut and the fitter produced two extra line segments. Widening
only the canvas of a temporary reference copy reproduced the correction.

The renderer now uses the horizontal ink bounds as well as the advance and
leaves four pixels of space at each ink edge. With the same tracer and settings,
the Inria terminal becomes one diagonal. Its maximum horizontal deviation from
the source side (after aligning the left ink edges) falls from four font units
to one. The two additional on-curve points elsewhere in the trace mark genuine
x extrema on the upper hook.

| Inria ampersand, 700 px | Source | Old canvas | Corrected canvas |
| --- | ---: | ---: | ---: |
| On-curve points | 21 | 25 | 23 |
| Straight segments | 5 | 7 | 5 |
| Cubic segments | 16 | 18 | 18 |
| Raster overlap | | 95.2% | 97.6% |

In the original 30 cases, 27 traced GLIFs were byte-identical. The other
changes were Inria R (structure +.009) and B (−.009). At render heights
240, 420, 700 and 1000 px, the corrected ampersand scored 97.1%, 96.9%,
97.6% and 97.7% overlap respectively. Point recovery still depends on input
resolution: at 240 px the trace recovered two of the source's five lines.

A separate planning failure is visible in Recursive Sans Casual A's capital C.
Its lower-right terminal has a horizontal cap from (525, 134) to (519, 134),
about 4.2 pixels at this size. It lies well inside the corrected canvas.
The planner selects a single corner between two curves there. This is a
candidate for investigating how the planner distinguishes a tiny authored
flat from a rounded corner.

### Recursive Sans Casual A, capital C

At 700 px the lower-right terminal ends in a horizontal edge 4.2 pixels wide.
Boundary smoothing could collapse its two corners to one, leaving a pointed
tip. The planner now checks the boundary before smoothing for a short level
edge between steep flanks. Where the samples support it, the two flank
intersections define the ends of a line. This check applies to horizontal and
vertical edges on clean raster inputs.

To evaluate this change, replay the 286 wide-corpus inputs at the default
settings. Compare filled reference and traced outlines using the nonzero
winding rule so overlapping ink stays filled. For the reported silhouette
IoU, render at a common scale with the reference's longer dimension at 560 px
and align ink bounding-box centers. Inspect the terminal separately at the
original input scale: whole-glyph IoU alone can hide a four-pixel detail.

On this C the default output grid produces a four-unit flat against six units
in the source. With snapping disabled it measures 5.855 units. On the default
grid, aligning the left ink bounds and measuring the top edge over the source
cap gives a mean vertical gap of 0.37 input pixels, down from 1.26. At 350
and 500 px the trace still produces a single corner. At 900 and 1000 px the
new plan also recovers the horizontal edge.

Four of 286 visible silhouettes improved and the other 282 GLIFs were
byte-identical. All four changes were in Recursive Sans Casual A: C (+0.541
percentage points of IoU), ampersand (+0.387), R (+0.163) and S (+0.046).
No glyph gained or lost a visible component or counter. Mean corpus IoU rose
from 97.1718% to 97.1757%. Two of the four scored lower on the existing
outline-structure metric, which also compares the source's point construction.

### Low-resolution Recursive C

The source's six-unit terminal spans 2.1 input pixels at a 350 px render
height and 3.0 at 500 px. Rounded shapes can have a short, level-looking run
of pixels at their crown. To distinguish them, measure the ink coverage across
each flank, then compare the observed tip against a flat cut, a pointed
intersection, and a tangent circular round. A shallow bow of around 0.1 px
can produce nearly the same raster as a flat, particularly at 350 px.

When the evidence favors a flat, score the new edge and its two flanks against
the input. Only the corner-side control of each flank may move. Apply the edit
to the corresponding nodes after simplification and before grid snapping.
Allowing the original corner split to replan the whole flank produced a cap
but degraded the adjoining bowl in Newsreader Italic e.

With the default two-unit output grid, Recursive C recovers six units of
horizontal edge at 350 px and four at 500 px. Eight subpixel placements at
each size gave one recovered flat at 350 and two at 500, including the
original placement at both sizes. For matched negative controls, replace the
source cap with a tangent quadratic round at three different setbacks and
render each across those same placements. None of the 48 rounded controls
acquired a flat.

The corpus comparison replays the same 286 glyphs at each resolution against
the tracer at `2289770`. Use the nonzero winding silhouette measure described
above. At 350 px only Recursive Sans Casual A C improved (+0.165 percentage
points of IoU). At 500 px the gains were Recursive C (+0.118), Recursive S
(+0.158) and Newsreader 72pt Italic x (+0.086). The other 854 GLIFs were
byte-identical, including every case at 700 px. No visible component or
counter was gained or lost.

The mean vertical error measured across C's source cap, with the traces
aligned to the left ink edge, falls from 1.18 to 0.00 input pixels at 350 px
and from 0.99 to 0.21 at 500 px. Both neighboring cubics survive.

### Moving the terminal across the pixel grid

At one raster placement either side of Recursive Sans Casual A's C terminal
can be fitted as a cubic. Moving the same drawing by a fraction of a pixel can
make one side straight, either during fitting or during cleanup. The previous
cap correction required a pair of cubics. At 500 px the coverage test found
the terminal in all 16 quarter-pixel placements, yet only seven traces kept it.

For a line meeting a cubic, the correction now measures the line and cubic
that survive cleanup. It checks coverage along the length of the line and
uses the cap endpoints on the requested output grid. A short return that
doesn't extend through the rows used to measure the flank is excluded.
The original two-cubic correction still runs before grid snapping.

| Recursive C placements recovered | 350 px, before → after | 500 px, before → after |
| --- | ---: | ---: |
| 4 × 4 quarter-pixel grid | 1 → 11 of 16 | 7 → 16 of 16 |
| 4 × 4 grid offset by one eighth of a pixel on each axis | 3 → 16 of 16 | 10 → 12 of 16 |

On the quarter-pixel grid, the five remaining misses at 350 px are ambiguous
under the flat-versus-round pixel test. Across both phase grids, none of 288
matched rounded C tips acquired a flat. On the quarter-pixel grid, Recursive
S improved from 1 to 12 of 16 at 350 px and from 9 to 15 at 500 px. Recursive
R kept its previous results.

The separate fixed-placement corpus replay against `2b6b1b8` covered 858
cases. Two traced GLIFs changed. At 350 px Recursive S gained 0.168
percentage points of nonzero silhouette IoU. At 500 px Newsreader 72pt Italic
e lost 0.017 percentage points. Its roughly 11-unit, slightly tilted source
edge was recovered as a 12-unit horizontal edge. No case gained or lost a component or counter.
All 286 traces at 700 px were byte-identical.
