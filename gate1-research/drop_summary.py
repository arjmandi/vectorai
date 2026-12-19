"""Source-paired development summaries. No held outcomes are consumed."""

import json

import numpy as np
from qa_report import draws
from surface_fit import ROOT

from common import save_csv

RATES = (13, 16, 2048)
STAGES = ("pilot", "refit")
N = len(RATES) * len(STAGES)


def read(name):
    return json.loads((ROOT / name).read_text())


def policies(s):
    out = {"row": s["row"]}
    for key, sub in s["profiles"].items():
        out.update({f"{m}_div{key}": v["correct"] for m, v in sub["gain"].items()})
    return out


def winner(counts, kinds, w):
    values = np.asarray([counts[k] for k in kinds])
    scores = values @ w.T
    return kinds[scores[:, 0].argmax()], scores.max(0)


def summary(stage, rate, rows, w):
    source = [r["rates"][str(rate)] for r in rows]
    entries = [policies(r) for r in source]
    counts = {k: [a[k] for a in entries] for k in entries[0]}
    n = w @ np.array([r["n"] for r in rows])
    f = [k for k in counts if k.startswith("field_")]
    d = [k for k in counts if k not in f]
    first, fscore = winner(counts, f, w)
    strongest, dscore = winner(counts, d, w)
    delta = 100.0 * (fscore - dscore) / n
    lo, hi, L, U = np.quantile(delta[1:], [0.025, 0.975, 0.025 / N, 1 - 0.025 / N])
    return dict(
        stage=stage,
        cap=rate,
        bytes=sum(r["cap"] for r in source),
        pieces=int(n[0]),
        row=sum(counts["row"]),
        two=sum(r["two"] for r in source),
        field=first,
        correct=int(fscore[0]),
        direct=strongest,
        best=int(dscore[0]),
        point=delta[0],
        lo=lo,
        hi=hi,
        sim_lo=L,
        sim_hi=U,
    ), [
        dict(stage=stage, cap=rate, method=k, correct=sum(v), total=int(n[0]))
        for k, v in counts.items()
    ]


def main():
    comparisons = []
    registry = []
    inventory = read("drop-split.json")["dev"]["rows"]
    w = draws([x["group"] for x in inventory], 708913)
    for stage in STAGES:
        rows = read(f"drop-{stage}.json")
        for a, b in zip(rows, inventory, strict=True):
            assert all(a[k] == b[k] for k in ("uid", "n", "group"))
        for rate in RATES:
            c, all_methods = summary(stage, rate, rows, w)
            comparisons.append(c)
            registry.extend(all_methods)
    save_csv(ROOT / "drop-development.csv", comparisons)
    save_csv(ROOT / "drop-settings.csv", registry)
    geometries = []
    for name, p in read("drop-planes.json").items():
        for rate in RATES:
            values = p[str(rate)]["counts"]
            geometries.append(dict(design=name, cap=rate, **values))
    save_csv(ROOT / "drop-geometry.csv", geometries)


if __name__ == "__main__":
    main()
