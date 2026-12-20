"""Descriptive source-paired uncertainty for the post-score fixed-plan ablations."""

import argparse
import csv
from collections import defaultdict

import numpy as np
from qa_report import DRAWS, draws, gain
from surface_fit import ROOT

from common import save_csv

PLANS = ("field", "prior")
DIRECT = ("prior", "single", "frozen", "stack", "tied")
SOLVES = ("field", "copy", "text")
MAPS = DIRECT + SOLVES
CONTRASTS = {"direct": DIRECT, "counts_only": ("copy",), "attention_only": ("text",)}
METRICS = ("pieces", "pairs", "targets")
FAMILY = 2 * len(PLANS) * len(CONTRASTS) * len(METRICS)
SEED = 740311


def observations(rows):
    by = defaultdict(dict)
    flags = {}
    for x in rows:
        i, j = int(x["i"]), int(x["site"])
        key = (i, j)
        target = int(x["target"])
        y = int(x["correct"])
        tag = (x["plan"], x["reader"], x["side"])
        if y not in (0, 1) or target not in (0, 1) or flags.setdefault(key, target) != target:
            raise ValueError("Invalid flag")
        if tag in by[key]:
            raise ValueError("Repeated prediction")
        by[key][tag] = y
    required = {(w, r, s) for w in PLANS for r in MAPS for s in ("before", "after")}
    if not by or any(set(x) != required for x in by.values()):
        raise ValueError("Incomplete crossing")
    return by, flags


def estimate(rows, expected, seed):
    values, t = observations(rows)
    groups = sorted(set(i for i, _ in values))
    if (len(groups), len(values), sum(t.values())) != expected:
        raise ValueError("Wrong number of documents, sites or targets")
    w = draws(groups, seed)
    assert w.shape == (DRAWS + 1, len(groups))
    positions = {i: a for a, i in enumerate(groups)}
    out = []
    for p in PLANS:
        for metric in METRICS:
            n = np.zeros(len(groups))
            counts = {r: np.zeros(len(groups)) for r in MAPS}
            for (i, j), v in values.items():
                if metric == "targets" and not t[i, j]:
                    continue
                k = positions[i]
                n[k] += 2 if metric == "pieces" else 1
                for r in MAPS:
                    a, b = v[p, r, "before"], v[p, r, "after"]
                    counts[r][k] += a + b if metric == "pieces" else a * b
            den = w @ n
            if (den <= 0).any():
                raise ValueError("Empty denominator")
            scores = {r: 100 * (w @ c) / den for r, c in counts.items()}
            for name, rivals in CONTRASTS.items():
                row = gain(scores, "field", rivals, adjust=FAMILY)
                out.append(
                    dict(
                        plan=p,
                        metric=metric,
                        versus=name,
                        n=int(den[0]),
                        field=int(counts["field"].sum()),
                        other=int(counts[row["rival"]].sum()),
                        groups=len(groups),
                        draws=DRAWS,
                        seed=seed,
                        family=FAMILY,
                        **row,
                    )
                )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=(768, 896))
    c = parser.parse_args().cap
    stem = ROOT / f"counter-held-{c}-messages.csv"
    with stem.open(newline="") as f:
        results = estimate(csv.DictReader(f), (34, 238, 124), SEED + int(c == 896))
    save_csv(ROOT / f"counter-held-{c}-message-limits.csv", results)
    print(c, len(results), sum(r["passes"] for r in results))
