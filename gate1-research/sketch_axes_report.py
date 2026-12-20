"""Paired effects of enforcing the measured pairs, on the same prefix."""

import json

import numpy as np
from qa_report import draws, gain
from sketch_run import read_sheet
from sketch_wire import MODES
from surface_fit import ROOT

from common import save_json


def measure(rows, cases):
    w = draws([r["group"] for r in cases], 78511)
    styles = {}
    audit = {}
    for family in MODES:
        seq = [r for r in rows if r["mode"] == family]
        if [(r["i"], r["version"]) for r in seq] != [(x["i"], x["version"]) for x in cases]:
            raise ValueError("Mismatched sources")
        counts = [r["counts"] for r in seq]

        def val(key, counts=counts):
            return w @ np.array([c[key] for c in counts], float)

        styles[family] = 100.0 * val("correct") / val("pieces")
        base = 100.0 * val("base") / val("pieces")
        if "base" in styles and not np.array_equal(base, styles["base"]):
            raise ValueError("Changed prefix")
        styles["base"] = base
        audit[family] = dict(
            seconds=sum(r["prep_s"] for r in seq),
            **{
                name: sum(r["projection"][name] for r in seq)
                for name in ("sse", "lower", "identity")
            },
        )
    tests = [
        gain(styles, a, [b], 1, 3)
        for a, b in (("axis", "base"), ("mixed", "base"), ("axis", "mixed"))
    ]
    return dict(
        seed=78511, draws=10000, groups=len({r["group"] for r in cases}), tests=tests, audit=audit
    )


if __name__ == "__main__":
    result = measure(json.loads((ROOT / "sketch-axes.json").read_text())["rows"], read_sheet())
    save_json(ROOT / "sketch-axes-checks.json", result)
    print(result["tests"])
