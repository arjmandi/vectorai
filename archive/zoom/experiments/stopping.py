"""One hidden source, several passages, decisions with finite cost."""

import json
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from src.data import OUT, RESULTS
from src.inspection import Sensor, independent
from src.read import NULL, SCORE

from .common import Trial, bootstrap, hull, write
from .inspect_native import choose


def initial(t):
    x = t.p.astype("d")
    y = np.column_stack([t.hit, ~t.hit.any(1)])

    def fun(z):
        alpha, b = z
        h = np.column_stack([x * alpha, np.full(len(x), b)])
        return (logsumexp(h, axis=1) - np.sum(y * h, axis=1)).mean()

    return minimize(fun, [1.0, -2.0], bounds=[(0.12, 4.0), (-12.0, 5.0)]).x.tolist()


def encode(t, null):
    return t.o[:, :, SCORE].astype("d") - null * t.o[:, :, NULL]


def learn(t):
    models = {}
    hit = t.hit.astype(bool)
    init = initial(t)
    for j, null in enumerate([0.0, 0.5, 1.0]):
        x = encode(t, null)
        for k, levels in enumerate([[0.10, 0.5, 0.9], [0.05, 0.25, 0.5, 0.75, 0.95]]):
            cuts = np.unique(
                np.quantile(np.concatenate([x[hit], x[~hit][: hit.sum()]]), levels)
            )
            sig = np.searchsorted(cuts, x)
            a, b = [0.5 + np.bincount(sig[m], minlength=len(cuts) + 1) for m in [~hit, hit]]
            g = (0.25 + np.bincount(sig[hit], weights=t.f1[hit], minlength=len(cuts) + 1)) / b
            models[str(2 * j + k)] = dict(
                init=init,
                null=null,
                cuts=cuts.tolist(),
                other=(a / a.sum()).tolist(),
                true=(b / b.sum()).tolist(),
                quality=g.tolist(),
            )
    return models


def sensor_data(t, model):
    a, b = model["init"]
    p = softmax(np.column_stack([a * t.p, np.full(len(t.i), b)]), axis=1)[:, :-1]
    sig = np.searchsorted(model["cuts"], encode(t, model["null"]))
    box = Sensor(*[np.array(model[k]) for k in ["other", "true", "quality"]])
    return p, sig, box


def variants(t, seq):
    with open(OUT / "bounded.json") as f:
        policy = json.load(f)
    from .bounded import policies

    for alias in ["dual-1.5", "dual-1.7", "two-1.5", "two-1.7", "two-2.5", "gap-2.5"]:
        win, n = policies(t, policy[alias])
        yield alias, win, n, np.zeros_like(win)
    for k in range(1, 9):
        win = seq[:, :k].argmax(1)
        yield "fixed" + str(k), win, np.full(len(win), k), np.zeros_like(win)


def act(t, seq, sensor, cost, kind):
    p, s, box = sensor
    z = time.perf_counter()
    if kind == "independent":
        w, n, ok = independent(p, s, box, cost)
        nodes = np.zeros(len(n))
    else:
        w, n, nodes = choose(p, s, box, cost, kind == "one")
        ok = np.arange(s.shape[1])[None, :] < n[:, None]
    direct = np.where(ok, seq, -np.inf).argmax(1)
    return w, direct, n, nodes, time.perf_counter() - z


def select():
    models = learn(Trial("tune", n=3072))
    t = Trial("check", n=3072)
    seq = t.p + 1.5 * encode(t, 0.5)
    tab = []
    for label, model in models.items():
        obs = sensor_data(t, model)
        for c in [
            0.00015,
            0.0005,
            0.001,
            0.002,
            0.003,
            0.005,
            0.01,
            0.015,
            0.025,
            0.04,
            0.06,
            0.10,
        ]:
            w, d, n, node, seconds = act(t, seq, obs, c, "exact")
            for mode, ans in [("bayes", w), ("direct", d)]:
                tab.append(
                    dict(
                        model=label,
                        cost=c,
                        mode=mode,
                        nodes=node.mean(),
                        seconds=seconds,
                        **t.measure(ans, n),
                    )
                )
        print(label, "done", flush=True)
    write("stopping_select", tab)
    picks = {}
    for budget in [1.5, 1.8, 2.1, 2.5, 3.0, 4.0]:
        pool = [r for r in tab if r["mode"] == "direct" and r["reads"] <= budget]
        if not pool:
            continue
        r = max(pool, key=lambda u: u["grounded"] + 0.3 * u["f1"] - 0.0005 * u["reads"])
        picks[str(budget)] = [r["model"], r["cost"]]
    print(picks, flush=True)
    (OUT / "inspection.json").write_text(
        json.dumps(dict(models=models, picks=picks), indent=2) + "\n"
    )


def assess(split):
    t = Trial(split, n=3072 if split == "check" else 0)
    seq = t.p + 1.5 * encode(t, 0.5)
    setup = json.loads((OUT / "inspection.json").read_text())
    tab = []
    trace = {}
    late = t.hit[:, 4:].any(1)

    def add(tag, w, n, node, elapsed=0.0):
        if tag in trace:
            return
        assert np.all(n >= 1)
        trace[tag] = np.column_stack([w, n, t.f1[t.i, w], t.hit[t.i, w], t.support[t.i, w]])
        tab.append(
            dict(
                method=tag,
                **t.measure(w, n),
                late=int(late.sum()),
                late_hit=t.hit[t.i, w][late].mean(),
                one=(n == 1).mean(),
                p95=np.quantile(n, 0.95),
                nodes=node.mean(),
                node_max=node.max(),
                decision_s=elapsed,
            )
        )

    for record in variants(t, seq):
        add(*record)
    base = []
    for label, (idx, c) in setup["picks"].items():
        model = setup["models"][idx]
        obs = sensor_data(t, model)
        for k in ["exact", "one", "independent"]:
            w, d, n, node, seconds = act(t, seq, obs, c, k)
            add(k + "-direct-" + label, d, n, node, seconds)
            add(k + "-bayes-" + label, w, n, node, seconds)
            if k == "exact":
                base.append(k + "-direct-" + label)
        q, r, box = obs
        w = (q * box.likelihood[r] * box.utility[r]).argmax(1)
        add("all-bayes-" + idx, w, np.full(len(w), 8), np.zeros_like(w))
    write("stopping_" + split, tab)
    np.savez_compressed(RESULTS / ("stopping_" + split + ".npz"), cluster=t.cluster, **trace)
    comparisons = []
    for key in base:
        for scope, prefix in [
            ("fixed", ("fixed",)),
            ("adaptive", ("fixed", "dual-", "two-", "gap-")),
            ("independent", ("fixed", "independent-", "one-")),
        ]:
            rows = [r for r in tab if r["method"].startswith(prefix)]
            budget = trace[key][:, 1].mean()
            value, i, j, weight = hull(
                [r["reads"] for r in rows], [r["grounded"] for r in rows], budget
            )
            a, b = rows[i]["method"], rows[j]["method"]
            delta = trace[key][:, 4] - weight * trace[a][:, 4] - (1 - weight) * trace[b][:, 4]
            v, lo, hi = bootstrap(delta, t.cluster, n=3000)
            comparisons.append(
                dict(
                    method=key,
                    scope=scope,
                    budget=budget,
                    left=a,
                    right=b,
                    weight=weight,
                    score=value,
                    delta=v,
                    lo=lo,
                    hi=hi,
                )
            )
    write("stopping_" + split + "_hull", comparisons)
    for z in tab:
        if z["method"] in base:
            print(
                split,
                z["method"],
                *[
                    round(z[k], 4)
                    for k in ["reads", "f1", "hit", "grounded", "nodes", "decision_s"]
                ],
                flush=True,
            )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            select()
        else:
            assess(job)
