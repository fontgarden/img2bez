#!/usr/bin/env python3
"""Render and score pinned UFO outlines using the normal img2bez CLI."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as ET

from structural_report import (
    RASTER_IOU_RE, align_to_reference, compare_glyphs, glyph_log_name, load_glif,
    resolve_glif,
)

HARNESS = Path(__file__).resolve().parent
ROOT = HARNESS.parent
COLUMNS = (
    "repo", "font_id", "family", "glyph", "split", "status", "score", "raster_iou", "contours",
    "oncurves", "segments", "line_mix", "hv", "ref_oncurves_matched",
    "traced_unmatched", "mean_ref_distance",
)


def export_ufo(font, repo_root, dest):
    archive = subprocess.check_output([
        "git", "-C", repo_root / font["repo"], "archive", "--format=tar",
        font["revision"], "--", font["ufo"],
    ])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")
    ufo = dest / font["ufo"]
    # Kerning and groups are unused for isolated glyphs. Some source UFOs
    # store them in forms the renderer cannot parse.
    for filename in ("kerning.plist", "groups.plist"):
        (ufo / filename).unlink(missing_ok=True)
    return ufo


def score_case(binary, renderer, extra, ufo, name, height, directory):
    directory.mkdir(parents=True)
    image = directory / "input.png"
    ref = directory / "reference.glif"
    trace = directory / "traced.glif"
    source = resolve_glif(ufo, name)
    if source is None:
        raise ValueError(f"Missing glyph {name} in {ufo}")
    # The renderer and structural scorer expect explicit contours. Several
    # Blocksync lowercase letters consist of one untransformed uppercase glyph.
    tree = ET.parse(source)
    outline = tree.find("outline")
    if outline is not None and outline.find("component") is not None:
        component = outline.find("component")
        if len(outline) != 1 or set(component.attrib) != {"base"}:
            raise ValueError(f"Unsupported composite in corpus: {source}")
        base = resolve_glif(ufo, component.attrib["base"])
        if base is None:
            raise ValueError(f"Missing component base in {source}")
        contours = ET.parse(base).findall("./outline/*")
        if not contours or any(part.tag != "contour" for part in contours):
            raise ValueError(f"Expected explicit contours in {base}")
        outline.remove(component)
        outline.extend(contours)
        tree.write(source, encoding="utf-8", xml_declaration=True)
    shutil.copyfile(source, ref)
    render = subprocess.check_output([renderer, ufo, name, image, "--height", str(height)], text=True)
    (directory / "render.txt").write_text(render)
    metrics = dict(line.split("=", 1) for line in render.splitlines() if "=" in line)
    log = directory / "trace.log"
    with log.open("w") as output:
        subprocess.run([binary, "--format", "glif", "--input", image, "--output", trace,
                        "--name", name, "--reference", ref, "--target-height", metrics["target_height"],
                        "--y-offset", metrics["y_offset"], *extra],
                       stdout=output, stderr=subprocess.STDOUT, check=True)
    iou = RASTER_IOU_RE.search(log.read_text())
    if iou is None:
        raise ValueError(f"Missing raster IoU in {log}")
    reference = load_glif(ref, name)
    aligned = align_to_reference(load_glif(trace, name), reference)
    return compare_glyphs(name, reference, aligned, 18.0) | {"raster_iou": float(iou["iou"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/img2bez")
    parser.add_argument("--renderer", type=Path,
                        default=HARNESS / "render-glyph/target/release/render-glyph")
    parser.add_argument("--manifest", type=Path, default=HARNESS / "font_corpus.json")
    parser.add_argument("--repo-root", type=Path, default=ROOT.parent,
                        help="Directory containing the font repository checkouts")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--split", choices=["train", "holdout", "all"], default="train")
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="Tracer options after --")
    args = parser.parse_args()
    extra = args.extra
    if extra and extra.pop(0) != "--":
        parser.error("Pass tracer options after --")
    fixed = {"--input", "--output", "--name", "--reference", "--format", "--target-height", "--y-offset"}
    if any(arg.split("=")[0] in fixed or arg.startswith(("-i", "-o", "-n")) for arg in extra):
        parser.error("Input, output, glyph, format and coordinate mapping are set by the corpus")
    binary = args.binary.resolve()
    renderer = args.renderer.resolve()
    manifest = json.loads(args.manifest.read_text())
    font_ids = [font.get("id", font["repo"]) for font in manifest["fonts"]]
    if len(set(font_ids)) != len(font_ids):
        parser.error("Each font must have a unique id")
    metadata = {"corpus": manifest, "split": args.split, "options": extra,
                "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                "renderer_sha256": hashlib.sha256(renderer.read_bytes()).hexdigest()}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for font, font_id in zip(manifest["fonts"], font_ids):
            ufo = export_ufo(font, args.repo_root, Path(tmp) / font_id)
            for split, names in manifest["splits"].items():
                if args.split not in ("all", split):
                    continue
                for name in font.get("split_overrides", {}).get(split, names):
                    case = args.out / font_id / glyph_log_name(name)
                    print(f"{font['family']} {name}", flush=True)
                    stats = score_case(binary, renderer, extra, ufo, name, manifest["height"], case)
                    rows.append(stats | {
                        "repo": font["repo"], "font_id": font_id, "family": font["family"], "split": split,
                    })
    with (args.out / "results.tsv").open("w", newline="") as output:
        writer = csv.DictWriter(output, COLUMNS, delimiter="\t", extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
