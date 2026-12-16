"""Recheck the published grades, without the reader, and stress-test the definition of a reversal."""

import csv
from collections import defaultdict
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def read(stem):
    with (OUT / f"cube_test_{stem}.csv").open(newline="") as src:
        return list(csv.DictReader(src))


def examine(group):
    assert set(group) == set(range(16))
    f = [Fraction(int(group[i]["numerator"]), int(group[i]["denominator"])) for i in range(16)]
    em = [int(group[i]["em"]) for i in range(16)]
    stop = [int(group[i]["capped"]) for i in range(16)]
    assert all(0 <= f[i] <= 1 and float(f[i]) == float(group[i]["f1"]) for i in range(16))
    out = {}
    for typ, values in (("overlap", f), ("exact", em)):
        edges = [(s, s | j) for j in (1, 2, 4, 8) for s in range(16) if not s & j]
        assert len(edges) == 32
        for scope, pairs in (
            ("any", edges),
            ("shown", [(s, t) for s, t in edges if s]),
            ("final", [(s, t) for s, t in edges if t == 15]),
            ("uncapped", [(s, t) for s, t in edges if not stop[s] and not stop[t]]),
        ):
            losses = [(s, t) for s, t in pairs if values[t] < values[s]]
            key = typ + "_" + scope + "_"
            out[key + "decline"] = int(bool(losses))
            out[key + "decreases"] = len(losses)
            out[key + "increases"] = sum(values[t] > values[s] for s, t in pairs)
            out[key + "edges"] = len(pairs)
            out[key + "large"] = int(
                any(values[s] - values[t] > Fraction(1, 10) for s, t in losses)
            )
        out[typ + "_full_beaten"] = int(any(values[m] > values[15] for m in range(1, 15)))
        out[typ + "_full_unique"] = int(all(values[m] < values[15] for m in range(1, 15)))
        for start in range(2):
            paths = [
                [0] + [sum(order[:i]) for i in range(1, 5)] for order in permutations((1, 2, 4, 8))
            ]
            paths = [path[start:] for path in paths]
            drops = [
                max(values[s] - values[t] for i, s in enumerate(path) for t in path[i:])
                for path in paths
            ]
            out[typ + ("_shown" if start else "_any") + "_forced"] = int(min(drops) > 0)
            out[typ + ("_shown" if start else "_any") + "_best_drop"] = float(min(drops))
    for k in range(5):
        out["size_" + str(k)] = float(mean(f[m] for m in range(16) if m.bit_count() == k))
    for k in range(4):
        out["step_" + str(k + 1)] = out["size_" + str(k + 1)] - out["size_" + str(k)]
    return out


def run():
    data = defaultdict(dict)
    for x in read("responses"):
        k = (int(x["book"]), int(x["item"]))
        m = int(x["mask"])
        assert m not in data[k]
        data[k][m] = x
    check = {(int(r["book"]), int(r["item"])): r for r in read("questions")}
    assert data.keys() == check.keys() and len(data) == 464
    scores = defaultdict(list)
    for k, raw in sorted(data.items()):
        row = examine(raw)
        assert row["overlap_any_decline"] == 1 - int(check[k]["all_monotone"])
        assert row["overlap_any_forced"] == 1 - int(check[k]["any_path"])
        assert row["overlap_any_decreases"] == int(check[k]["down"])
        assert row["overlap_any_best_drop"] == 2 * float(check[k]["path_error"])
        assert row["overlap_final_edges"] == 4 and row["overlap_any_edges"] == 32
        scores[k[0]].append(row)
    books = sorted(scores)
    assert len(books) == 19
    metrics = list(row)
    totals = np.array([[sum(item[t] for item in scores[b]) for t in metrics] for b in books])
    n = np.array([len(scores[b]) for b in books])
    rng = np.random.default_rng(12873)
    index = rng.integers(len(n), size=(20000, len(n)))
    weights = np.array([(index == i).sum(axis=1) for i in range(len(n))]).T
    values = (weights @ totals) / (weights @ n)[:, None]
    lo, hi = np.quantile(values, [0.025, 0.975], axis=0)
    with (OUT / "cube_test_reversals.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "questions", "total", "mean", "lower", "upper"])
        for i, k in enumerate(metrics):
            t = totals[:, i].sum()
            writer.writerow([k, n.sum(), t, t / n.sum(), lo[i], hi[i]])
    print(
        "Validated", len(data), "questions in", len(scores), "works over", len(metrics), "metrics"
    )


if __name__ == "__main__":
    run()
