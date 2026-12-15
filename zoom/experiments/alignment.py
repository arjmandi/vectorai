"""Audit all accepted results with a high-node integration and a separate symmetry identity."""

import csv

import numpy as np

from src.data import RESULTS

from .common import write
from .long_eval import draw, reference, reference_table


def aligned_reference(a, b, values):
    # The test generator perturbs only the first position of one title.
    # See THEORY Section 19 for the sign of each matched-address comparison.
    assert len(a) == len(b) and a[0] > b[0] and np.array_equal(a[1:], b[1:])
    first = np.argpartition(-b, 5)[:5]
    first = first[np.argsort(-b[first])]
    assert first[0] == 0
    d = len(a)
    path = [0, d]
    for j in first[1:4]:
        path.extend([int(j + d), int(j)])
    lookup = {int(row[0]): row[1:] for row in values}
    # Intervals separate all different-index groups. Exact algebra resolves each pair.
    for j in range(8):
        for u in path[: j + 1]:
            for v, s in lookup.items():
                if v not in path[: j + 1] and u % d != v % d:
                    assert lookup[u][j] > s[j + 8]
    lower = np.array([sum(lookup[u][j] for u in path[: j + 1]) for j in range(8)])
    high = np.array([sum(lookup[u][j + 8] for u in path[: j + 1]) for j in range(8)])
    k = int(lower.argmax())
    assert lower[k] > np.delete(high, k).max()
    return np.array([*path, k + 1])


def dense_reference(p, mid):
    # A universal bound for this generator, using its smallest possible probability.
    # Both titles have over 300,000 entries. The exact test only needs the nine largest.
    assert len(p) == 1000000 and p.min() >= 0.15 and min(mid, len(p) - mid) > 300000
    top = np.argpartition(-p, 9)[:9]
    best = top[np.argsort(-p[top])]
    assert np.min(-np.diff(p[best])) > 1.0e-14
    assert (len(p) + 8) * np.exp(-100) < 1.0e-14
    assert 0.15 / (len(p) + 8) > 7 * (1.0 / 75000**2 + 4 * np.exp(-100))
    return np.r_[best[:8], 8]


def audit():
    traces = {}
    for run in ["million", "aligned"]:
        with (RESULTS / f"{run}_detail.csv").open() as f:
            for row in csv.DictReader(f):
                ident = (row["kind"], int(row["case"]))
                traces.setdefault(ident, []).append((run, row))
    rng = np.random.default_rng(6109402)
    d = 1000000
    table, q, _ = reference_table(d)
    checked = []
    for group in ["sparse", "mixed", "dense", "mirror"]:
        for i in range(64):
            a, b = draw(rng, d, group)
            p = np.r_[a, b]
            extra = np.full((18, 17), np.nan)
            base = reference(p, len(a), table, q, extra)
            if group == "dense":
                chosen = dense_reference(p, len(a))
                method = "concentration"
            elif group == "mirror":
                chosen = aligned_reference(a, b, extra)
                method = "matched_sign"
            else:
                assert base[9] == 1
                chosen = base[:9]
                method = "integral"
            if base[9] == 1:
                assert np.array_equal(base[:9], chosen)
            for run, row in traces[group, i]:
                valid = int(row["outcome"])
                proposed = np.array([int(row[f"index_{k}"]) for k in range(9)])
                match = np.array_equal(proposed, chosen)
                if valid == 1:
                    assert match, (run, row, chosen)
                checked.append(
                    dict(
                        run=run,
                        kind=group,
                        case=i,
                        method=row["method"],
                        audit=method,
                        raw_ok=int(base[-1] == 1),
                        forced=int(valid == 2),
                        direct=int(valid >= 1),
                        changed=int(valid >= 1 and not match),
                        unresolved=int(valid < 1 and base[-1] != 1),
                        stop=int(chosen[8]),
                    )
                )
        print(group, "verified", flush=True)
    write("alignment_details", checked)
    result = []
    for run, name in dict.fromkeys((r["run"], r["method"]) for r in checked):
        a = [r for r in checked if r["run"] == run and r["method"] == name]
        result.append(
            dict(
                run=run,
                method=name,
                n=len(a),
                **{
                    u: sum(t[u] for t in a)
                    for u in ["raw_ok", "forced", "direct", "changed", "unresolved"]
                },
            )
        )
    write("alignment", result)


if __name__ == "__main__":
    audit()
