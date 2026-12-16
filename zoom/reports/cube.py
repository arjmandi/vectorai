"""Assemble the passage experiment using only published numerical outcomes and predictions."""

import json
from collections import defaultdict
from fractions import Fraction

from .books import OUT
from .lab import LAB, table

FILE = OUT / "Vectorai-Passages.html"


def payload(panel="test"):
    assert panel in ("test", "pilot")
    base = f"cube_{panel}_"
    groups = defaultdict(dict)
    forecast = defaultdict(dict)
    for r in table(base + "responses"):
        m = int(r["mask"])
        assert m.bit_count() == int(r["size"])
        assert float(Fraction(int(r["numerator"]), int(r["denominator"]))) == float(r["f1"])
        k = int(r["book"]), int(r["item"])
        assert m not in groups[k]
        groups[k][m] = int(r["tokens"]), float(r["f1"])
    for r in table(base + "forecast"):
        mode = r["task"]
        if mode not in ("edge", "direct"):
            continue
        k = int(r["book"]), int(r["item"])
        assert k in groups and mode not in forecast[k]
        length = int(r["width"])
        assert length == (32 if mode == "edge" else 16)
        forecast[k][mode] = [float(r[f"x{j}"]) for j in range(length)]
    assert groups.keys() == forecast.keys()
    if panel == "test":
        assert len(groups) == 464 and len({k[0] for k in groups}) == 19
    records = []
    for k in sorted(groups):
        assert len(groups[k]) == 16 and len(forecast[k]) == 2
        price, actual = zip(*(groups[k][m] for m in range(16)), strict=True)
        assert all(t > 0 for t in price) and 0 <= min(actual) <= max(actual) <= 1
        records.append(
            dict(book=k[0], item=k[1], price=list(price), actual=list(actual), **forecast[k])
        )
    return records


def render():
    page = (LAB / "cube.html").read_text()
    for slot, path in [("STYLE", "cube.css"), ("CORE", "cube-core.js"), ("APP", "cube-app.js")]:
        marker = "/*" + slot + "*/"
        body = (LAB / path).read_text()
        assert page.count(marker) == 1 and "</script>" not in body
        page = page.replace(marker, body)
    data = json.dumps(payload(), allow_nan=False, separators=(",", ":"))
    assert page.count("/*DATA*/") == 1
    return page.replace("/*DATA*/", data.replace("<", "\\u003c"))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    FILE.write_text(render())
    print(FILE.name, FILE.stat().st_size)
