"""Replay lexical-credit contrasts from anonymous book totals."""

import csv
import sys

import numpy as np

from src.azalea_compare import weights
from src.cress_grade import selected
from src.guten import check
from src.poppy_decision import book, designs
from src.poppy_store import read
from src.salvia import CHANGE, DETAIL, DRAWS, METRICS, RATES, SCALES, SEED
from src.thyme import FORMER
from src.tulip import ROOT
from src.velocity_store import check_seals

from .common import write
from .salvia_inputs import replay


def summary(names, t, w):
    data = t.sum(0)
    moves = w.sum(0)
    rows = []
    for i, k in enumerate(names):
        for h, level in enumerate(SCALES):
            item = dict(name=k, width=level, n=1800)
            item.update(dict(zip(METRICS, data[i, h], strict=True)))
            item.update(dict(zip(CHANGE, moves[i], strict=True)))
            rows.append(item)
    return rows


def compare(names, base, data):
    with np.load(ROOT / "results" / "poppy_test_books.npz") as f:
        direct = np.flatnonzero(designs(book(f["policies"].tolist()))["direct"])
        check(f["names"].tolist() == names[:772])
    raw = np.arange(772, 900)
    indices = np.arange(len(names))
    subjects = (
        [r["name"] for r in read("choice")]
        + [r["name"] for r in selected()]
        + [FORMER, *DETAIL[:2]]
    )
    check(len(subjects) == len(set(subjects)) == 16)
    blank, copy = (names.index(k) for k in DETAIL[:2])
    alternatives = dict(
        former=[names.index(FORMER)], blank=[blank], copy=[copy], direct=direct, raw=raw
    )
    pairs = []
    for key in subjects:
        i = names.index(key)
        pairs.extend((i, tag, idx) for tag, idx in alternatives.items())
    pairs.extend(
        (names.index(k), "original", [j]) for k, j in zip(DETAIL[2:], [blank, *base], strict=True)
    )
    draws = weights(60, DRAWS, SEED)
    check(np.array_equal(indices, np.arange(data.shape[1])))
    out = []
    for u, metric in enumerate(RATES):
        x = data[..., u] * (100.0 / 1800)
        x = np.concatenate((x, x.mean(2, keepdims=True)), axis=2)
        # Cache maxima for the two large sets. The paired resampling weights
        # are always the same, including in the shorter one-policy contrasts.
        best = {}
        for tag, idx in (("direct", direct), ("raw", raw)):
            v = x[:, idx].reshape(60, -1)
            vals = np.concatenate(
                [(a @ v).reshape(len(a), len(idx), 4).max(1) for a in np.array_split(draws, 25)]
            )
            best[tag] = vals
        for i, k, idx in pairs:
            mine = draws @ x[:, i]
            ref = best[k] if k in best else draws @ x[:, idx[0]]
            diff = mine - ref
            choice = np.array(idx)[x[:, idx].sum(0).argmax(0)]
            intervals = np.quantile(diff[1:], [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4], axis=0)
            for h, width in enumerate((*SCALES, "mean")):
                lo, hi, a, b = intervals[:, h]
                out.append(
                    dict(
                        subject=names[i],
                        against=k,
                        controls=len(idx),
                        metric=metric,
                        width=width,
                        n=1800,
                        best=names[choice[h]],
                        mine=mine[0, h],
                        rival=ref[0, h],
                        delta=diff[0, h],
                        lo=lo,
                        hi=hi,
                        sim_lo=a,
                        sim_hi=b,
                        draws=DRAWS,
                        seed=SEED,
                    )
                )
        print("verified", metric, len(out), flush=True)
    return out


def main(action):
    check(action in ("export", "replay"))
    check_seals(
        "SALVIA-PLAN",
        "SALVIA-CORE",
        "SALVIA-INPUT-CODE",
        "SALVIA-BOOKS",
        "SALVIA-REPORT-CODE",
        "THYME-BOOKS",
        "POPPY-GRADED",
        "POPPY-SELECTED",
        "POPPY-DECISION-CODE",
        "CRESS-TEST-GRADED",
        "AZALEA-REPORT-CODE",
    )
    names, base, t, w = replay()
    for tag, rows in [("summary", summary(names, t, w)), ("paired", compare(names, base, t))]:
        stem = "salvia_" + tag
        if action == "export":
            write(stem, rows)
        with (ROOT / "results" / (stem + ".csv")).open() as f:
            for ref, item in zip(csv.DictReader(f), rows, strict=True):
                check(ref.keys() == item.keys())
                for k, v in item.items():
                    if ref[k] != str(v):
                        check(np.isclose(float(v), float(ref[k]), rtol=1.0e-10, atol=1.0e-9))
        print("verified", action, tag, len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
