"""Compare six trained propagation heads on identical requests and proposals."""

import csv
import sys
from itertools import product

import numpy as np

from src.data import RESULTS, squad

from .common import bootstrap, write

POLICIES = ("only", "mixed_0.01", "prior_0.0")
METRICS = ("em", "f1", "hit", "grounded", "reads", "tokens")
PAIRS = [
    ("qflow", "qlocal"),
    ("qflow", "qonce"),
    ("dflow", "dlocal"),
    ("dflow", "donce"),
    ("dflow", "qflow"),
    ("donce", "qonce"),
    ("dlocal", "qlocal"),
    ("dflow", "main"),
    ("qflow", "main"),
]


def compare(split):
    group = squad(split).cluster
    data = {}
    check = None
    original = None
    for tag in sorted({q for pair in PAIRS for q in pair}):
        base = RESULTS / f"competition_{tag}_{split}"
        with np.load(base.with_suffix(".npz")) as f, base.with_suffix(".csv").open() as stream:
            labels = {row["method"]: row for row in csv.DictReader(stream)}
            rows = f["rows"]
            if check is None:
                check = rows
                original = f["fixed8"]
            assert np.array_equal(rows, check)
            assert np.array_equal(original, f["fixed8"])
            if split == "check":
                assert len(rows) == len(np.unique(rows)) == 3072
                assert rows.min() >= 0 and rows.max() < len(group)
            else:
                assert np.array_equal(np.sort(rows), np.arange(len(group)))
            for key in POLICIES:
                val = f[key][:, : len(METRICS)]
                assert np.allclose(
                    val.mean(0), [float(labels[key][k]) for k in METRICS], atol=1.0e-12, rtol=0.0
                )
                data[tag, key] = val
    clusters = group[check]
    out = []
    for (a, b), policy in product(PAIRS, POLICIES):
        left, right = data[a, policy], data[b, policy]
        for j, k in enumerate(METRICS):
            v = left[:, j] - right[:, j]
            delta, lo, hi = bootstrap(v, clusters)
            out.append(
                dict(
                    head=a,
                    control=b,
                    policy=policy,
                    metric=k,
                    n=len(v),
                    groups=len(np.unique(clusters)),
                    left=left[:, j].mean(),
                    right=right[:, j].mean(),
                    delta=delta,
                    lo=lo,
                    hi=hi,
                    positive=(v > 0).sum(),
                    negative=(v < 0).sum(),
                )
            )
    write("heads_" + split, out)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("test", "adv", "check")
        compare(job)
