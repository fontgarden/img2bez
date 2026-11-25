# Changelog

This file records the changes in each release of img2bez.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
img2bez uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.1.0 (not released)

The first release on crates.io.

### Library

- `trace`, `trace_file`, `trace_gray`, and `trace_sdf` return an `Outline` in neutral em space.
- `place` and `trace_place` position an outline in a font.
- `trace_glyph` and `trace_glyph_path` return a `Glyph` that serializes to GLIF, JSON, or SVG.
- `trace_masters` and `trace_place_masters` trace a set of masters into interpolation-compatible outlines.
- `fit_smooth_contours` fits boundary samples from a procedural source.
- `write_into_ufo` and `trace_into_ufo` write one glyph into a UFO.
- `TraceError::InvalidInput` reports an option or a dimension that is out of range.
- `TraceError::InvalidGlyphName` reports a glyph name that a UFO cannot hold.

### Command line

- `img2bez` traces one image into a UFO, a GLIF file, JSON, or an SVG path.
- `img2bez masters` traces one image for each master of a designspace.
- `img2bez new-font` creates a designspace and one empty UFO for each master.
- `img2bez stats` prints the image statistics that select the source profile.

### Behavior to know

- Transparent glyph images are composited onto white paper for tracing and evaluation.
- Canvas and custom-box placement preserve the vertical offset of the ink within the selected frame.
- Smooth-G2 tracing retains its periodic spline through cleanup. Grid rounding and chamfers would change its curvature and are skipped in this mode.
- `new-font` checks every output path before writing. `masters` rejects explicit designspace source layers until it can write to them.

- A write to an existing UFO changes only the `.glif` file of the glyph and, for a new glyph, `glyphs/contents.plist`.
- When a write replaces a glyph, the anchors, guidelines, lib, and note of the glyph stay. The contours, components, and advance change.
- The learned decision heads are off by default. The `img2bez` command enables them with `IMG2BEZ_CORNER_HEAD=1` and `IMG2BEZ_SITE_HEAD=1`. The library does not read these variables.
- `TraceOptions::default()` is equal to `TraceOptions::for_profile(Profile::Wild)`, the options that the command uses.
- The outline for a given image can change between 0.x releases.
- The `experimental-refit` feature is not stable and is not part of the documented API.
