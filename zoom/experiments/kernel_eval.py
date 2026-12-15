"""One positive measurement table, two certificates and a fallback for unresolved queries."""

import json
import sys
import time
from functools import lru_cache

import numpy as np

from src.data import OUT, RESULTS
from src.moments import decision, rule, separated
from src.support import contributions, direct, path_value

from .common import write
from .support_eval import Evidence


def panel(split, prior):
    d = Evidence(split, prior)
    cfg = json.loads((OUT / f"support_{prior}.json").read_text())
    for i in range(d.n):
        r = d.record(i, cfg)
        yield r, d.labels(i)[:, 3], d.truth[i]


@lru_cache(maxsize=64)
def orders(d, k):
    return [1, 2, 3, 4, 5, 6]


def score(y, total, idx, count):
    return 2 * y[idx[:count]].sum() / (total + count)


def study(split, prior, learn=False):
    if learn:
        assert split == "tune" and prior == "lexical"
    else:
        chosen = json.loads((OUT / "quadrature.json").read_text())
    prev = np.load(RESULTS / f"support_{split}_{prior}.npz")["nested"]
    tag = f"kernel_{split}_{prior}"
    summary = []
    traces = []
    eligibility = {}
    start = time.perf_counter()
    for i, (r, y, total) in enumerate(panel(split, prior)):
        k = min(r.count, 8)
        d = r.degree
        v = contributions(r, k)
        w, m = decision(v)
        exp = path_value(v, w)
        assert np.array_equal(w, prev[i, :k]) and m == prev[i, -1]
        baseline = score(y, total, w, m)

        @lru_cache(maxsize=512)
        def block(order, kind="fit", d=d, k=k, r=r):
            weights = rule(d, k, order, kind)
            estimate = weights.apply(r)
            return weights, estimate

        ref, z = block(0)
        assert np.max(abs(v - z)) < 2.0e-10
        matches = decision(z)
        row = dict(
            i=i,
            d=d,
            k=k,
            exact=len(ref.x),
            regular=(d + k + 1) // 2,
            baseline=baseline,
            exact_diff=int(not np.array_equal(matches[0], w) or matches[1] != m),
        )
        if i < 256:
            assert np.max(abs(v - direct(r, k))) < 2.0e-10
        todo = [("fit", order) for order in orders(d, k)]
        if not learn:
            todo = [
                ("fit", 1),
                ("fit", 2),
                ("fit", 3),
                ("fit", 4),
                ("jacobi", chosen["order"]),
                ("fit", chosen["order"]),
            ]
        for kind, n in dict.fromkeys(todo):
            table, a = block(n, kind)
            lo, hi = table.bounds(a)
            if np.min(v - lo) < -1.0e-10 or np.min(hi - v) < -1.0e-10:
                raise ArithmeticError("Envelope escaped")
            path, cnt = decision(a)
            cert = separated(lo, hi)
            ok = cert is not None
            if ok:
                assert np.array_equal(cert[0], w) and cert[1] == m
            if len(table.x) >= len(ref.x):
                ok = False
                work = len(ref.x)
            else:
                work = len(table.x) + (0 if ok else len(ref.x))
            rec = dict(
                early=int(ok),
                work=work,
                canonical_work=(work if ok else work - len(ref.x) + row["regular"]),
                ordered=int(np.array_equal(w, path)),
                stop=int(m == cnt),
                both=int(np.array_equal(w, path) and m == cnt),
                approx_f1=score(y, total, path, cnt),
                regret=exp[m - 1] - path_value(v, path)[cnt - 1],
                max_error=np.max(abs(v - a)),
                width=np.max(hi - lo),
            )
            eligibility.setdefault((kind, n), []).append(list(rec.values()))
            if not learn and kind == "fit" and n == chosen["order"]:
                row.update(rec)
        traces.append(row)
        if (i + 1) % 1024 == 0:
            print(tag, i + 1, round(time.perf_counter() - start, 1), flush=True)
    for (kind, n), records in eligibility.items():
        avg = np.mean(records, axis=0)
        val = dict(zip(rec, avg, strict=True))
        target = dict(
            method=kind,
            order=n,
            n=len(records),
            exact=np.mean([q["exact"] for q in traces]),
            baseline=np.mean([q["baseline"] for q in traces]),
            **val,
        )
        summary.append(target)
        print(
            tag,
            kind,
            n,
            *[round(target[k], 5) for k in ["early", "work", "both", "approx_f1", "regret"]],
            flush=True,
        )
    write(tag, summary)
    write(tag + "_details", traces)
    if learn:
        # Keep a single fixed order for every corpus.
        best = min(summary, key=lambda x: x["work"])
        (OUT / "quadrature.json").write_text(json.dumps(dict(order=best["order"]), indent=2) + "\n")


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "choose":
            study("tune", "lexical", True)
        else:
            split, prior = job.split("-")
            study(split, prior)
