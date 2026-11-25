"""Write a side-by-side HTML proof from a research run's results.tsv and GLIFs."""

import argparse
import csv
from html import escape
from pathlib import Path

from fontTools.pens.pointPen import PointToSegmentPen
from fontTools.pens.svgPathPen import SVGPathPen

from structural_report import Glyph, glyph_bbox, glyph_log_name, load_glif


def outline_panel(glyph: Glyph, label: str, frame: str, radius: float) -> str:
    path = SVGPathPen(None)
    pen = PointToSegmentPen(path)
    handles = []
    markers = []
    anchors = controls = 0
    for contour in glyph.contours:
        pen.beginPath()
        points = contour.points
        for i, point in enumerate(points):
            pen.addPoint((point.x, point.y), segmentType=point.typ)
            prev = points[i - 1]
            if point.typ != "move" and prev.oncurve != point.oncurve:
                handles.append(f'M{prev.x:g},{prev.y:g}L{point.x:g},{point.y:g}')
            if point.oncurve:
                anchors += 1
            else:
                controls += 1
            marker = "anchor" if point.oncurve else "control"
            markers.append(f'<circle class="{marker}" cx="{point.x:g}" cy="{point.y:g}" '
                           f'r="{radius if point.oncurve else radius * .75:g}"/>')
        pen.endPath()
    return (
        f'<figure><figcaption><b>{label}</b> · {anchors} on-curve · {controls} off-curve</figcaption>'
        f'<svg role="img" aria-label="{label} outline" viewBox="{frame}"><g transform="scale(1,-1)">'
        f'<path class="outline" d="{path.getCommands()}"/><path class="handles" d="{" ".join(handles)}"/>'
        f'{"".join(markers)}</g></svg></figure>'
    )


def glyph_pair(folder: Path, name: str) -> str:
    pair = [load_glif(folder / f"{file}.glif", name) for file in ("reference", "traced")]
    boxes = [box for glyph in pair if (box := glyph_bbox(glyph))]
    if not boxes:
        return "<p>Both outlines are empty.</p>"
    left = min(b[0] for b in boxes)
    bottom = min(b[1] for b in boxes)
    right = max(b[2] for b in boxes)
    top = max(b[3] for b in boxes)
    size = max(right - left, top - bottom, 1) * 1.1
    frame = f"{(left + right - size)/2:g} {(-top - bottom - size)/2:g} {size:g} {size:g}"
    return '<div class="pair">' + "".join(
        outline_panel(glyph, label, frame, size / 125)
        for glyph, label in zip(pair, ("Source", "Trace"))
    ) + '</div>'


def write_proof(output: Path) -> Path:
    with (output / "results.tsv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    rows.sort(key=lambda row: (row["glyph"] != "ampersand", row.get("font_id") or row["repo"], row["glyph"]))
    sections = []
    for row in rows:
        font_id, name = row.get("font_id") or row["repo"], row["glyph"]
        folder = Path(font_id) / glyph_log_name(name)
        title = f'<h2>{escape(name)} <small>{escape(row["family"])}</small></h2>'
        if row["status"] == "ok":
            content = glyph_pair(output / folder, name)
            content += (f'<p>Structure {float(row["score"]):.3f} · Raster IoU {float(row["raster_iou"]):.1f}% · '
                        f'<a href="{escape((folder / "input.png").as_posix())}">Input raster</a></p>')
        else:
            content = f'<p>{escape(row["status"])}</p>'
        sections.append(f'<article>{title}{content}</article>')
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Outline proofs</title>
<style>
*{box-sizing:border-box}body{font:16px/1.45 system-ui,sans-serif;color:#202326;margin:2rem auto;
max-width:64rem;padding:0 1rem}h1,h2,p{margin:.5rem 0}small,figcaption{font-weight:normal}
article{border-top:1px solid #bfc6c9;padding:1rem 0;break-inside:avoid}.pair{display:grid;
grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}figure{margin:0}svg{display:block;width:100%;
max-height:21rem;background:#f7f8f8}.outline{fill:#e0e4e5;stroke:#30383b}.handles{fill:none;
stroke:#ab6241}.outline,.handles,circle{vector-effect:non-scaling-stroke}.anchor{fill:#16517e;
stroke:white;stroke-width:1px}.control{stroke:#ad5126;fill:white}a{color:#16517e}
</style><h1>Outline proofs</h1><p>Blue points lie on the outline. Hollow points are curve controls.
Each pair shares a coordinate frame and scale.</p>"""
    dest = output / "proof.html"
    dest.write_text(page + "\n".join(sections) + "</html>\n", encoding="utf-8")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Research run directory")
    print(write_proof(parser.parse_args().output))
