"""Reallocate reading words across questions using complete-support probabilities."""

import json
import sys

import numpy as np
from catboost import CatBoostClassifier

from src.allocate import utility
from src.bundles import likelihood, path
from src.data import OUT, RESULTS

from .allocation import evaluate, inputs, learn, model_scores
from .common import bootstrap, write
from .evidence_data import papers
from .evidence_study import gather, panel

DEPTHS = (2, 3, 6, 12)


def corpus(split):
    p = panel(split)
    x = inputs(p, split)
    if split == "dev":
        fold = np.unique(p["group"], return_inverse=True)[1] % 4
        raw = np.empty(p["truth"].shape)
        for k in range(4):
            net = learn(p, x, fold != k)
            raw[fold == k] = model_scores(net, p, x)[fold == k]
    else:
        net = CatBoostClassifier().load_model(str(OUT / "allocation.cbm"))
        raw = model_scores(net, p, x)
    lens = np.ones_like(raw, dtype=int)
    i = 0
    for paper in papers(split):
        for gold in paper.gold:
            if not gold:
                continue
            lens[i, : len(paper.docs)] = [len(t.split()) for t in paper.docs]
            i += 1
    assert i == len(raw)
    rank = np.argsort(-raw, axis=1, kind="stable")
    words = np.cumsum(gather(lens, rank), axis=1)
    target = [int(words[np.arange(i), np.minimum(k, p["size"]) - 1].sum()) for k in DEPTHS]
    return p, raw, lens, target


def evaluate_paths(data, temperature=1.0, length_power=0.0, objective="complete", convexify=True):
    p, raw, lens, targets = data
    prob = utility(raw, p["ok"], temperature, 0.0)
    # Candidate order is fixed across all requested budgets.
    weight = np.where(p["ok"], prob / (lens**length_power), -1.0e6)
    order = np.argsort(-weight, axis=1, kind="stable")
    length = np.minimum(p["size"], 32)
    seq = gather(lens, order)
    cumulative = seq.cumsum(1)
    vals = likelihood(prob, order, p["ok"])
    if objective == "mixed":
        v = (vals["complete"] + vals["recall"]) / 2
    elif objective == "unnormalized":
        v = gather(prob, order).cumsum(1)
    elif objective == "fixed":
        return [(order, np.minimum(k, length), None, cumulative) for k in DEPTHS]
    else:
        v = vals[objective]
    solutions = path(cumulative, v, length, targets, convexify)
    assert np.all(np.diff(np.array([s.sizes for s in solutions]), axis=0) >= 0)
    return [(order, s.sizes, s, cumulative) for s in solutions]


def trial(d, params):
    p, raw, lens, targets = d
    out = []
    for depth, result in zip(DEPTHS, evaluate_paths(d, **params), strict=True):
        rank, size, sol, cost = result
        stats = evaluate(p, rank, size)
        out.append(dict(depth=depth, **{k: v.mean() for k, v in stats.items()}))
    return out


def choose():
    data = corpus("dev")
    rows = []
    for temp in [0.5, 0.75, 1.0, 1.5]:
        for power in [0.0, 0.35, 0.7, 1.0]:
            for goal in ["complete", "mixed", "recall"]:
                opt = dict(temperature=temp, length_power=power, objective=goal)
                for s in trial(data, opt):
                    rows.append(dict(**opt, **s))
    write("bundles_select", rows)
    chosen = {}
    for target in ["complete", "mixed", "recall"]:
        candidates = [r for r in rows if r["depth"] == 3 and r["objective"] == target]
        order = max(
            candidates,
            key=lambda r: r[target] if target != "mixed" else (r["recall"] + r["complete"]) / 2,
        )
        chosen[target] = {k: order[k] for k in ["temperature", "length_power", "objective"]}
    print(chosen, flush=True)
    (OUT / "bundles.json").write_text(json.dumps(chosen, indent=2) + "\n")


def test():
    data = corpus("test")
    p, raw, lens, targets = data
    cases = json.loads((OUT / "bundles.json").read_text())
    cases.update(
        myopic=dict(**cases["complete"], convexify=False),
        fixed=dict(objective="fixed"),
        normalized=dict(objective="recall", temperature=0.75),
        density=dict(objective="recall", temperature=0.75, length_power=1.0),
        direct_density=dict(objective="unnormalized", temperature=1.0, length_power=1.0),
    )
    # A query-blind baseline puts all its first passages first, then all seconds, etc.
    groups = {
        "all": p["size"] > 0,
        "multi": p["truth"].sum(1) > 1,
        "single": p["truth"].sum(1) == 1,
        "resolved": p["flag"] == "resolved",
    }
    rows = []
    diff = []
    output = {}
    trace = {}
    for key, opts in cases.items():
        results = evaluate_paths(data, **opts)
        for k, budget, (order, count, solution, cost) in zip(DEPTHS, targets, results, strict=True):
            metrics = evaluate(p, order, count)
            words = cost[np.arange(len(count)), count - 1]
            assert words.sum() <= budget
            output[key, k] = metrics
            trace[key + "_rank"] = order[:, :32].astype("i2")
            trace[f"{key}_{k}"] = np.column_stack([count, words, *metrics.values()])
            for group, use in groups.items():
                rows.append(
                    dict(
                        method=key,
                        group=group,
                        depth=k,
                        n=use.sum(),
                        budget=budget,
                        unspent=budget - words.sum(),
                        words=words[use].mean(),
                        word95=np.quantile(words[use], 0.95),
                        mean=count[use].mean(),
                        p95=np.quantile(count[use], 0.95),
                        maximum=count[use].max(),
                        **{a: v[use].mean() for a, v in metrics.items()},
                        aggregate_relaxation_gap=(solution.relaxation - solution.value) / len(words)
                        if solution and solution.relaxation is not None
                        else "",
                    )
                )
                if group == "all":
                    print(
                        key,
                        k,
                        round(words.mean(), 2),
                        round(count.mean(), 2),
                        *[round(data[use].mean(), 4) for data in metrics.values()],
                        flush=True,
                    )
    write("bundles_test", rows)
    np.savez_compressed(
        RESULTS / "bundles_details.npz",
        id=p["id"],
        group=p["group"],
        columns=["count", "words", "hit", "recall", "complete", "precision"],
        **trace,
    )
    for target in ["complete", "mixed", "recall"]:
        for k in DEPTHS:
            for control in ["fixed", "density", "normalized", "direct_density", "myopic"]:
                for group in ["all", "multi"]:
                    use = groups[group]
                    for stat in ["complete", "recall", "hit"]:
                        a = output[target, k][stat]
                        b = output[control, k][stat]
                        v, lower_ci, u = bootstrap((a - b)[use], p["group"][use], n=2500)
                        diff.append(
                            dict(
                                target=target,
                                k=k,
                                control=control,
                                group=group,
                                metric=stat,
                                difference=v,
                                lo=lower_ci,
                                hi=u,
                            )
                        )
    write("bundles_paired", diff)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "choose":
            choose()
        elif s == "test":
            test()
        else:
            raise ValueError(s)
