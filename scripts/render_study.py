"""Measure SVG direction and curve geometry at several output sizes."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

from scripts.benchmark import write_csv
from vectorai.affine import Affine
from vectorai.render import CX, CY, UNIT, WIDTH, functions, render, segments

ROOT = Path(__file__).resolve().parents[1]


def measure(m, width, columns, error):
    svg = render(m, width, columns, error)
    xml = ET.fromstring(svg)
    angles = []
    for arrow in xml.findall(".//{*}polyline"):
        a, b = arrow.attrib["points"].split()[:2]
        x1, y1 = map(float, a.split(","))
        x2, y2 = map(float, b.split(","))
        x = ((x1 + x2) / 2 - CX) / UNIT
        y = (CY - (y1 + y2) / 2) / UNIT
        observed = math.atan2(y1 - y2, x2 - x1)
        angles.append(abs(math.degrees(observed - math.atan(m.a * x + m.b * y + m.c))))
    chords = segments(m, width, error)
    sample = functions(m)
    measured = []
    for a, ya, b, yb, _ in chords:
        for i in range(1, 32):
            f = i / 32
            exact = sample(a + (b - a) * f)[0]
            line = ya + (yb - ya) * f
            measured.append(abs(line - exact) * UNIT * width / WIDTH)
    assert max(measured) <= error
    return dict(
        width=width,
        arrows=len(angles),
        chords=len(chords),
        max_deg=max(angles),
        target_px=error,
        chord_bound_px=max(c[-1] for c in chords),
        max_sampled_px=max(measured),
        svg_bytes=len(svg.encode()),
    )


def main():
    m = Affine.load((ROOT / "results/field.vaf").read_bytes())
    (ROOT / "output").mkdir(exist_ok=True)
    (ROOT / "output/Direction-field.svg").write_text(render(m, 1360, 25, 0.05))
    write_csv(
        ROOT / "results/render.csv",
        [measure(m, w, round(w / 54), 0.05) for w in [512, 1024, 1360, 2048, 4096, 8192]],
    )


if __name__ == "__main__":
    main()
