import json
import sys
from itertools import product

import numpy as np

from src.data import OUT, RESULTS
from src.flow import penalty, replay
from src.read import GAP, NULL, SCORE
from src.stages import replay as simulate
from src.stages import solve

from .common import Trial, bootstrap, write


def panels(split):
    n = 1536 if split == "tune" else 0
    a = Trial(split, n)
    b = Trial(split, n, model="roberta")
    assert np.array_equal(a.ids, b.ids)
    a.ll = penalty(a.o, 1.0, 13.0, 0.5)
    b.ll = penalty(b.o, 1.5, 10.0, 1.0)
    a.margin = a.o[:, :, SCORE] - 0.5 * a.o[:, :, NULL]
    return a, b


def evaluate(a, b, params, check=False):
    first = a.ll * params["initial"]
    second = b.ll * params["residual"]
    need = (a.margin < params["margin"]) | (a.o[:, :, GAP] < params["gap"])
    w, cheap_reads, r = simulate(a.p, first, second, need)
    if check:
        for i in a.i:

            def cheap(j, i=i):
                return first[i, j], need[i, j], False

            def strong(j, i=i):
                return second[i, j], True

            assert solve(a.p[i], cheap, strong) == (w[i], bool(need[i, w[i]]), cheap_reads[i], r[i])
    return stats(a, b, w, cheap_reads, r, need[a.i, w])


def stats(a, b, w, cheap_reads, r, large):
    values = np.column_stack(
        [
            np.where(large, getattr(b, key)[a.i, w], getattr(a, key)[a.i, w])
            for key in ["em", "f1", "hit", "support"]
        ]
    )
    summary = dict(
        cheap=float(np.mean(cheap_reads)),
        large=float(np.mean(r)),
        units=float(np.mean(cheap_reads) + 5 * np.mean(r)),
        large_answer=float(np.mean(large)),
        **dict(zip(["em", "f1", "hit", "support"], values.mean(0), strict=True)),
    )
    return summary, values


def choose():
    a, b = panels("tune")
    table = []
    for initial, residual, margin, gap in product(
        [0.2, 0.4, 0.7, 1.0, 1.4],
        [0.0, 0.25, 0.5, 1.0, 1.6],
        [0.0, 6.0, 9.0, 11.0, 13.0, 15.0, 18.0, 1.0e4],
        [0.0, 1.0, 2.0, 3.0, 5.0, 8.0],
    ):
        if margin > 100 and gap:
            continue
        row = dict(initial=initial, residual=residual, margin=margin, gap=gap)
        result, _ = evaluate(a, b, row)
        table.append(dict(**row, **result))
    opt = {}
    for role, select in [
        ("handoff", lambda r: r["residual"] == 0),
        ("staged", lambda r: r["residual"] > 0),
    ]:
        for budget in [2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 12.0, 16.0, 20.0, 48.0]:
            eligible = [r for r in table if select(r) and r["units"] <= budget]
            if not eligible:
                continue
            best = max(
                eligible,
                key=lambda v: (
                    0.5 * v["f1"] + 0.35 * v["support"] + 0.15 * v["hit"] - 0.0001 * v["units"]
                ),
            )
            opt[f"{role}-{budget}"] = {k: best[k] for k in ["initial", "residual", "margin", "gap"]}
    write("cascade_tune", table)
    (OUT / "cascade.json").write_text(json.dumps(opt, indent=2) + "\n")


def test():
    a, b = panels("test")
    table = []
    values = {}

    def add(name, out):
        r, x = out
        table.append(dict(method=name, **r))
        values[name] = x

    for name, p in [("small", a), ("large", b)]:
        w, n = replay(p.p, p.ll)
        big = np.full(len(n), p is b)
        add(name, stats(a, b, w, n * (~big), n * big, big))
        if name == "small":
            add("handoff-all", stats(a, b, w, n, 1, True))
        q = p.p + 1.5 * (p.o[:, :, SCORE] - (1.0 if p is b else 0.5) * p.o[:, :, NULL])
        for k in [1, 2, 4, 8]:
            add(name + "-" + str(k), stats(a, b, q[:, :k].argmax(1), k * (~big), k * big, big))
    opts = json.loads((OUT / "cascade.json").read_text())
    for name, params in opts.items():
        add(name, evaluate(a, b, params, check=True))
    write("cascade_test", table)
    for r in table:
        print(
            r["method"],
            *[round(r[k], 4) for k in ["cheap", "large", "f1", "hit", "support"]],
            flush=True,
        )
    paired = []
    for label, v in values.items():
        if label not in opts:
            continue
        for other in ["small-8", "large-8", "large", "handoff-all"]:
            for j, k in enumerate(["em", "f1", "hit", "support"]):
                q, lo, hi = bootstrap(v[:, j] - values[other][:, j], a.cluster, n=2500)
                paired.append(
                    dict(policy=label, control=other, metric=k, difference=q, lo=lo, hi=hi)
                )
    write("cascade_pairs", paired)
    np.savez_compressed(RESULTS / "cascade.npz", cluster=a.cluster, **values)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "choose":
            choose()
        else:
            test()
