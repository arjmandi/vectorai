"""Validation of posterior arithmetic and prediction of still hidden innovations."""

import sys
from collections import defaultdict
from time import perf_counter as clock

import numpy as np

from src.cress_access import books
from src.cress_kg import (
    KERNELS,
    PRIMARY,
    Gaussian,
    correlation,
    enumerate_paths,
    program,
    value_slow,
)
from src.cress_store import table
from src.guten import check
from src.velocity_store import check_seals

from .common import write


def trace(i, req, archive, matrix):
    graph = program(req.edges)
    p = enumerate_paths(req.edges)
    check(len(p) == graph.paths)
    weights = np.array([1.0, 0.35])
    base = req.prior @ weights
    a, b = (Gaussian(base, (0.08**2) * matrix, req.groups, k) for k in ("rank", "closed"))
    account = archive.account()
    pilot = dict(
        requests=1,
        paths=len(p),
        prompts=len(req.inputs),
        reads=0,
        comparisons=0,
        probes=0,
        max_mean=0.0,
        max_cov=0.0,
        max_value=0.0,
        ties=0,
        native=0.0,
        direct=0.0,
    )
    for step in range((len(req.inputs) if i == 0 else 0) + 1):
        for key, x, y in (("max_mean", a.estimate(), b.estimate()), ("max_cov", a.cov, b.cov)):
            pilot[key] = max(pilot[key], float(np.max(np.abs(x - y))))
        u = a.estimate()
        choice, value, _ = graph.profile(u)
        tot = u[p].sum(1)
        check(np.array_equal(p[tot.argmax()], choice) and abs(value - tot.max()) < 1.0e-12)
        if a.observed.all():
            break
        t = clock()
        v, cost = a.value(graph)
        pilot["native"] += clock() - t
        pilot["probes"] += cost
        again, _ = b.value(graph)
        left = np.flatnonzero(~a.observed)
        pilot["max_value"] = max(pilot["max_value"], np.max(np.abs(v[left] - again[left])))
        if step in (0, 3):
            t = clock()
            slopes = a.slopes(left)
            result = np.array([value_slow(tot, s[p].sum(1)) for s in slopes])
            pilot["direct"] += clock() - t
            pilot["comparisons"] += len(left)
            pilot["max_value"] = max(pilot["max_value"], np.max(np.abs(v[left] - result)))
        j = np.round(v, 11).argmax()
        pilot["ties"] += int(j != np.round(again, 11).argmax())
        if i == 0:
            paid = account.buy(j)
            for x in (a, b):
                x.reveal(j, paid.post @ weights)
            pilot["reads"] += 1
    check(max(pilot[k] for k in ("max_mean", "max_cov", "max_value")) < 1e-10)
    return pilot


def measure(req, archive, order, kind, cov, out):
    d = np.linalg.eigvalsh(cov).min()
    check(d > 0.1499)
    state = [Gaussian(req.prior[:, j], cov, req.groups) for j in range(2)]
    account = archive.account()
    last = 0
    for stop in (0, 1, 3, 8):
        for u in order[last:stop]:
            obs = account.buy(u)
            for j in range(2):
                state[j].reveal(u, obs.post[:, j])
        last = stop
        for j, g in enumerate(state):
            hidden = ~g.observed[req.groups]
            z = out[(kind, j, stop)]
            z["minimum"] = min(z.get("minimum", 2.0), d)
            z["questions"] += 1
            z["calls"] += int(g.observed.sum())
            z["inputs"] += int(req.inputs[g.observed].sum())
            z["remaining"] += int(hidden.sum())
            if not hidden.any():
                z["empty"] += 1
            actual = archive.post[:, j]
            delta = actual - g.prior
            err = actual - g.estimate()
            if stop == 0:
                avg = np.bincount(req.groups, weights=delta) / np.bincount(req.groups)
                diff = np.abs(delta - avg[req.groups])
                z["copies"] += len(delta) - len(avg)
                z["maxdiff"] = max(z["maxdiff"], diff.max())
                z["mistied"] += np.count_nonzero(diff > 1e-10)
                z["diff2"] += diff @ diff
            if hidden.any():
                z["avg2"] += np.mean(err[hidden] ** 2)
                z["avg1"] += np.mean(np.abs(err[hidden]))
            z["mean"] += delta[hidden].sum()
            z["total2"] += np.sum(delta[hidden] ** 2)
            z["abs"] += np.abs(err[hidden]).sum()
            z["squared"] += np.sum(err[hidden] ** 2)
            for h in req.intervals():
                v = err[h][hidden[h]]
                if len(v):
                    z["layers"] += 1
                    z["centered"] += np.sum((v - v.mean()) ** 2)
                else:
                    z["empty_layers"] += 1


METRICS = "questions calls inputs remaining empty layers empty_layers minimum copies maxdiff mistied diff2 mean total2 abs squared avg1 avg2 centered".split()


def main(action):
    check(action in ("export", "verify"))
    check_seals(
        "CRESS-KG-PLAN",
        "CRESS-CHECK-PLAN",
        "CRESS-KG-CODE",
        "CRESS-ACCESS-CODE",
        "CRESS-CHECK-CODE",
    )
    metrics = []
    tests = []
    rng = np.random.default_rng(8149)
    for r, _, records in books("val"):
        out = defaultdict(lambda: defaultdict(float))
        for i, (req, archive) in enumerate(records):
            order = rng.permutation(len(req.inputs))
            for k in KERNELS:
                cov = correlation(k, req.kernels, req.groups)
                measure(req, archive, order, k, cov, out)
                if i < 2 and k == PRIMARY:
                    tests.append(dict(book=r["book"], index=i, **trace(i, req, archive, cov)))
        for (k, j, stop), record in out.items():
            check(len(set(record) - set(METRICS)) == 0)
            metrics.append(
                dict(
                    book=r["book"],
                    kernel=k,
                    target=("f1", "hit")[j],
                    depth=stop,
                    **{u: record[u] for u in METRICS},
                )
            )
        print("verified book", r["book"], len(tests), flush=True)
    for tag, rows in [("innovations", metrics), ("oracle", tests)]:
        if action == "export":
            write("cress_" + tag, rows)
        for ref, row in zip(table(tag), rows, strict=True):
            check(row.keys() == ref.keys())
            for key, x in row.items():
                if key not in ("native", "direct") and ref[key] != str(x):
                    check(np.isclose(float(x), float(ref[key]), rtol=1.0e-10, atol=1.0e-10))
    print("verified", action, len(metrics), len(tests))


if __name__ == "__main__":
    main(sys.argv[1])
