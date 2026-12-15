"""Measure multi-level support utility and the numerical work needed to preserve choices."""

import json
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

from src.data import CACHE, OUT, RESULTS
from src.support import (
    contributions,
    direct,
    distribution,
    field,
    independent,
    optimum,
    order_matrix,
    path_value,
    rule,
    solve,
)

from .common import bootstrap, hull, write


class Evidence:
    def __init__(self, split, prior="lexical"):
        with np.load(CACHE / f"support-{split}.npz") as raw:
            for k, v in raw.items():
                setattr(self, k, v)
        self.split = split
        self.n = len(self.lengths)
        self.offset = 2 * np.r_[0, np.cumsum(self.lengths)]
        assert self.offset[-1] == len(self.slices) - 1
        self.panel = prior
        if prior != "lexical":
            rerank = np.load(CACHE / f"pair-model-{split}-{prior}.npy")[: self.n]
            scale = json.loads((OUT / f"pair_{prior}.json").read_text())["direct"]
            self.prior = self.prior + scale * rerank
        self.valid = np.arange(4)[None, :] < self.lengths[:, None]
        self.prior[~self.valid] = -1.0e5

    def labels(self, i):
        return self.sents[self.ptr[i] : self.ptr[i + 1]]

    def parts(self, i):
        for j in range(self.offset[i], self.offset[i + 1], 2):
            a, b, c = self.slices[j : j + 3]
            yield (self.indices[a:b], self.scores[a:b]), (self.indices[b:c], self.scores[b:c])

    def record(self, i, cfg):
        p = softmax(self.prior[i, : self.lengths[i]] * cfg["scale"])
        components = []
        for pair in self.parts(i):
            a = [
                (ix, np.clip(expit(u * cfg["slope"] + cfg["intercept"]), 1.0e-6, 1 - 1.0e-6))
                for ix, u in pair
            ]
            components.append(a)
        return distribution(self.ptr[i + 1] - self.ptr[i], p, components)

    def calibrate(self):
        assert self.split == "tune"
        target = np.full(self.n, -1)
        scores = []
        labels = []
        for i in range(self.n):
            y = self.labels(i)[:, 3]
            if y.sum() != self.truth[i]:
                continue
            for j, (a, b) in enumerate(self.parts(i)):
                x, k = a
                w, v = b
                if y[x].sum() and y[w].sum() and y[x].sum() + y[w].sum() == self.truth[i]:
                    target[i] = j
                    scores.extend([k, v])
                    labels.extend([y[x], y[w]])
        keep = np.flatnonzero(target >= 0)

        def pair_loss(scale):
            z = self.prior[keep] * scale
            return np.mean(logsumexp(z, axis=1) - z[np.arange(len(z)), target[keep]])

        t = minimize(pair_loss, [1.0], bounds=[(0.05, 4.0)]).x[0]
        u = np.concatenate(scores)
        y = np.concatenate(labels)

        def text_loss(par):
            v = par[0] * u + par[1]
            return np.mean(np.logaddexp(v, 0.0) - y * v)

        a, b = minimize(text_loss, [1.0, 0.0], bounds=[(0.025, 4.0), (-4.0, 4.0)]).x
        params = dict(scale=t, slope=a, intercept=b, calibration_pairs=len(keep), instances=len(y))
        (OUT / f"support_{self.panel}.json").write_text(json.dumps(params, indent=2) + "\n")
        print(self.panel, params, flush=True)


def results(rec, pool, benchmark=False):
    # Labels and truth counts are explicitly absent from the model input.
    n = rec.count
    k = min(n, 8)
    start = time.perf_counter()
    v = contributions(rec, k)
    z = optimum(order_matrix(v))
    time_exact = time.perf_counter() - start
    ind = independent(v)
    ma = path_value(v, z)
    ind_value = np.asarray([v[s, j].sum() for j, s in enumerate(ind)])
    expected = field(rec, np.ones(1))[0][:, 0]
    x, w = rule((rec.degree + 1) // 2, "lower")
    recall = field(rec, x)[0] @ (w / x)
    lead = np.full(n, 1.0e5)
    bestpair = rec.components[rec.weights.argmax()]
    pure = np.zeros(n)
    selected = []
    for ids, p, _, norm in bestpair:
        lead[ids] = pool[ids, 2]
        pure[ids] = p / norm
        selected.append(ids[p.argmax()])
    cover = pure.copy()
    cover[selected] += 1.0

    def top(a):
        return np.argsort(-a, kind="stable")[:k]

    rankings = {
        "lexical": top(pool[:, 0]),
        "lead_pair": top(-lead),
        "page_scores": top(pure),
        "one_each": top(cover),
        "marginal": top(expected),
        "recall": top(recall),
        "nested": z,
    }
    predictions = {label: [a[:j] for j in range(1, k + 1)] for label, a in rankings.items()}
    predictions["independent"] = ind
    calibrated = {label: path_value(v, a) for label, a in rankings.items()}
    calibrated["independent"] = ind_value
    profile = dict(
        n=n,
        k=k,
        degree=rec.degree,
        exact_order=(rec.degree + k + 1) // 2,
        expected_nested=ma.mean(),
        expected_independent=ind_value.mean(),
        expected_marginal=calibrated["marginal"].mean(),
        order_changes=int(not np.array_equal(rankings["marginal"], z)),
        independent_changes=int(any(not set(ind[j]).issubset(ind[j + 1]) for j in range(k - 1))),
        exact_s=time_exact,
    )
    if benchmark:
        start = time.perf_counter()
        decision = solve(rec, k, orders=(2, 4, 8))
        sec = time.perf_counter() - start
        start = time.perf_counter()
        ref = direct(rec, k)
        comparison = optimum(order_matrix(ref))
        ref_s = time.perf_counter() - start
        profile.update(
            certified=int(decision.certified),
            nodes=decision.nodes,
            stages=decision.stages,
            last=decision.last,
            mismatch=int(not np.array_equal(decision.order, z)),
            adaptive_s=sec,
            direct_s=ref_s,
            direct_error=np.max(np.abs(v - ref)),
            direct_changes=int(not np.array_equal(comparison, z)),
            direct_loss=ma.mean() - path_value(v, comparison).mean(),
        )
        assert not profile["mismatch"]
        assert profile["direct_error"] < 2.0e-10
        for mesh in [1, 2, 3, 4, 6, 8]:
            approx = contributions(rec, k, mesh)
            choice = optimum(order_matrix(approx))
            profile[f"change_{mesh}"] = int(not np.array_equal(choice, z))
            profile[f"loss_{mesh}"] = ma.mean() - path_value(v, choice).mean()
            profile[f"error_{mesh}"] = np.max(np.abs(v - approx))
    return predictions, calibrated, profile


def summarize(guesses, y, total, words):
    k = len(guesses)
    hits = y[guesses].sum()
    return [
        k,
        words[guesses].sum(),
        hits / k,
        hits / total,
        2 * hits / (total + k),
        int(hits == total == k),
        int(hits == total),
        int(hits > 0),
    ]


def assess(split, prior="lexical", benchmark=True):
    d = Evidence(split, prior)
    cfg = json.loads((OUT / f"support_{prior}.json").read_text())
    results_per_method = {}
    timing = []
    path = {}
    t0 = time.perf_counter()
    names = ["count", "words", "precision", "recall", "f1", "exact", "complete", "hit"]
    for i in range(d.n):
        raw = d.labels(i)
        r = d.record(i, cfg)
        guesses, values, profile = results(r, raw[:, :3], benchmark)
        timing.append(profile)
        y = raw[:, 3]
        words = raw[:, 1]
        for tag, preds in guesses.items():
            n = len(preds)
            stats = np.array([summarize(ids, y, d.truth[i], words) for ids in preds])
            fixed = stats[np.minimum(np.arange(8), n - 1)]
            j = values[tag].argmax()
            adaptive = stats[j]
            results_per_method.setdefault(tag, []).append(np.vstack([fixed, adaptive]))
            if tag in ["nested", "independent", "marginal"]:
                path.setdefault(tag, []).append(
                    [*np.pad(preds[-1], (0, 8 - n), constant_values=-1), j + 1]
                )
        if (i + 1) % 1024 == 0:
            print(split, prior, i + 1, round(time.perf_counter() - t0, 2), flush=True)
    tag = "support_" + split + "_" + prior
    write(tag + "_solver", timing)
    write(tag + "_solver_summary", [{k: np.mean([t[k] for t in timing]) for k in timing[0]}])
    arr = {k: np.array(v) for k, v in results_per_method.items()}
    np.savez_compressed(
        RESULTS / (tag + ".npz"),
        **path,
        truth=d.truth,
        columns=names,
        nested_scores=arr["nested"],
        independent_scores=arr["independent"],
        marginal_scores=arr["marginal"],
    )
    stats = []
    interval = []
    groups = np.arange(d.n)
    for label, z in arr.items():
        for j, level in enumerate([1, 2, 3, 4, 5, 6, 7, 8, "stop", "mean"]):
            value = z[:, j] if j < 9 else z[:, :8].mean(1)
            other = arr["nested"][:, j] if j < 9 else arr["nested"][:, :8].mean(1)
            stats.append(
                dict(
                    method=label, level=level, n=d.n, **dict(zip(names, value.mean(0), strict=True))
                )
            )
            if j in [0, 1, 2, 3, 7, 8, 9]:
                point, lower_ci, h = bootstrap(other[:, 4] - value[:, 4], groups, n=2500)
                interval.append(
                    dict(control=label, level=level, metric="f1", diff=point, lo=lower_ci, hi=h)
                )
        print(
            label,
            "mean",
            round(z[:, :8, 4].mean(), 5),
            "stop",
            np.round(z[:, 8, :7].mean(0), 5),
            flush=True,
        )
    write(tag, stats)
    write(tag + "_paired", interval)
    curves = []
    target = arr["nested"][:, 8]
    for key in ["count", "words"]:
        col = names.index(key)
        for scope, pool in [("own", ["nested"]), ("all", list(arr))]:
            points = [(t, j, arr[t][:, j]) for t in pool for j in range(8)]
            vals = [a[:, 4].mean() for t, j, a in points]
            work = [a[:, col].mean() for t, j, a in points]
            goal = target[:, col].mean()
            if min(work) > goal:
                continue
            best, ix, iy, v = hull(work, vals, goal)
            a, b, x = points[ix]
            c, e, y = points[iy]
            diff, lo, hi = bootstrap(target[:, 4] - v * x[:, 4] - (1 - v) * y[:, 4], groups, n=2500)
            curves.append(
                dict(
                    budget=key,
                    scope=scope,
                    cost=goal,
                    policy=target[:, 4].mean(),
                    best_fixed_mix=best,
                    left=a + str(b + 1),
                    right=c + str(e + 1),
                    mix=v,
                    diff=diff,
                    lo=lo,
                    hi=hi,
                )
            )
    write(tag + "_hull", curves)


if __name__ == "__main__":
    prior = sys.argv[1]
    for task in sys.argv[2:]:
        if task == "calibrate":
            Evidence("tune", prior).calibrate()
        else:
            assess(task, prior, benchmark=(task == "test" and prior == "lexical"))
