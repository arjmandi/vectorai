"""Adaptive width versus all fixed-width forecasters and their optimal random mixtures."""

import argparse
import time

import numpy as np

from src.data import RESULTS
from src.windows import Windows

from .aperture_eval import Data, text_signal
from .common import write

WIDTHS = np.arange(30, 383)
LEVELS = np.array([0.90, 0.95, 0.975, 0.99])
METHODS = ["hot", "joint", "soft", "points", "overlap"]


def all_widths(law):
    """First maximum in source order. The full sequence handles all larger caps."""
    n = law.n
    x = np.arange(n)
    w = WIDTHS[WIDTHS < n]
    if not len(w):
        return np.zeros(len(WIDTHS), int), np.ones(len(WIDTHS))
    left = x[: n - w[0] + 1]
    end = w[:, None] + left
    valid = end <= n
    value = law.B[end.clip(max=n)] - law.A[left]
    value[~valid] = -np.inf
    np.clip(value, 0.0, 1.0, out=value, where=valid)
    best = value.argmax(1)
    confidence = value[np.arange(len(w)), best]
    return np.pad(best, (0, len(WIDTHS) - len(w))), np.pad(
        confidence, (0, len(WIDTHS) - len(w)), constant_values=1.0
    )


def observe(name, tag):
    p = Data(name, tag)
    p.targets()
    n = len(p.ids)
    eligible = p.actual.any(1)
    address = p.actual.argmax(1)
    selected = (p.prior + 2.0 * p.evidence).argmax(1)
    chosen = eligible & (selected == address)
    # Two distinct contracts. In one the correct address has been supplied and is available.
    # In the other we actually select one paragraph first. A wrong paragraph costs tokens too.
    start = time.perf_counter()
    for task in ["conditional", "retrieved"]:
        row = np.flatnonzero(eligible) if task == "conditional" else np.arange(n)
        ranks = address[row] if task == "conditional" else selected[row]
        doc = p.ids[row, ranks]
        length = p.lengths[doc]
        hits = np.zeros((len(row), len(METHODS), len(WIDTHS)), bool)
        adaptive = np.empty((len(row), len(METHODS), len(LEVELS)), int)
        predicted = np.zeros_like(adaptive, dtype="f")
        for i, (r, j, d, m) in enumerate(zip(row, ranks, doc, length, strict=True)):
            mass, raw = p.gather(r, j)
            q, ids = p.tokens(r, j)
            assert m == len(mass) == len(ids)
            laws = [Windows.posterior(raw, temp=t) for t in (1.7, 1.0, 2.5)]
            laws.extend(
                [Windows(mass.astype("d") / mass.sum(dtype="d")), Windows(text_signal(q, ids))]
            )
            for k, law in enumerate(laws):
                left, v = all_widths(law)
                assert np.all(np.diff(v) >= -1e-11)
                level = np.searchsorted(np.maximum.accumulate(v), LEVELS - 1.0e-14)
                adaptive[i, k] = level
                predicted[i, k] = v[level]
                if not p.actual[r, j]:
                    continue
                start_char = p.spans[p.dp[d] + left, 0]
                end_char = p.spans[p.dp[d] + left + np.minimum(WIDTHS, m) - 1, 1]
                target = p.target[r]
                covered = (
                    (start_char[:, None] <= target[:, 0]) & (end_char[:, None] >= target[:, 1])
                ).any(1)
                hits[i, k] = covered
            if (i + 1) % 2048 == 0:
                print(name, task, i + 1, round(time.perf_counter() - start, 1), flush=True)
        np.savez_compressed(
            RESULTS / f"location_{name}_{task}.npz",
            rows=row,
            group=p.group[row],
            rank=ranks,
            original=address[row],
            eligible=eligible[row],
            correct=chosen[row],
            length=length,
            hits=hits,
            level=adaptive.astype("i2"),
            pred=predicted,
        )


def frontier(cost, quality, target):
    """Attainable population hull. Return the best quality and actual endpoints."""
    x, y = cost, quality
    keep = []
    for j in range(len(x)):
        if keep and x[keep[-1]] == x[j]:
            if y[keep[-1]] >= y[j]:
                continue
            keep.pop()
        if keep and y[j] <= y[keep[-1]]:
            continue
        while len(keep) > 1:
            a, b = keep[-2:]
            if (x[b] - x[a]) * (y[j] - y[b]) < (x[j] - x[b]) * (y[b] - y[a]):
                break
            keep.pop()
        keep.append(j)
    i = np.searchsorted(x[keep], target, side="right")
    if i == 0:
        if target < x[keep[0]] - 1e-8:
            raise ValueError("Impossible budget")
        i = 1
    if i == len(keep):
        s = keep[-1]
        return y[s], s, s, 1.0, np.asarray(keep)
    a, b = keep[i - 1 : i + 1]
    w = (x[b] - target) / (x[b] - x[a])
    return w * y[a] + (1 - w) * y[b], a, b, w, np.asarray(keep)


def fixed_curve(hits, price, labels, values, weights, n=3000):
    """Resample source articles. Rebuild the best static hull in every replicate."""
    # The best fixed method varies by width. Costs are the same across estimators.
    unique, idx = np.unique(labels, return_inverse=True)
    ct = np.bincount(idx)
    # Aggregate sufficient statistics once per source. Reoptimization below uses the
    # bootstrap budget, not the originally observed budget.
    grouped = np.zeros((len(unique), hits.shape[1], hits.shape[2]))
    total = np.zeros((len(unique), price.shape[1]))
    for j in range(len(unique)):
        which = idx == j
        grouped[j] = hits[which].sum(0)
        total[j] = price[which].sum(0)
    value = np.bincount(idx, weights=values)
    charge = np.bincount(idx, weights=weights)
    rng = np.random.default_rng(59121)
    draw = rng.multinomial(len(unique), np.full(len(unique), 1.0 / len(unique)), size=n)
    estimates = []
    for i in range(0, n, 160):
        use = draw[i : i + 160].astype("d")
        count = use @ ct
        observed = use @ value / count
        budget = use @ charge / count
        quality = (use @ grouped.reshape(len(unique), -1)).reshape(len(use), hits.shape[1], -1)
        quality = quality.max(1) / count[:, None]
        cost = (use @ total) / count[:, None]
        for c, q, b, v in zip(cost, quality, budget, observed, strict=True):
            z, _, _, _, seq = frontier(c, q, b)
            charge_target = np.interp(v, q[seq], c[seq]) if v <= q[seq[-1]] + 1.0e-10 else np.nan
            estimates.append((v - z, charge_target - b, charge_target / b))
    return np.asarray(estimates)


def summarize(name):
    rows = []
    diff = []
    fixed = []
    for task in ["conditional", "retrieved"]:
        raw = np.load(RESULTS / f"location_{name}_{task}.npz")
        group = raw["group"]
        labels = raw["original"]
        eligible = raw["eligible"]
        length = raw["length"]
        idx = raw["level"]
        pred = raw["pred"]
        outcome = raw["hits"]
        assert np.all(length > 0)
        place = np.arange(len(length))
        prices = np.minimum(length[:, None], WIDTHS)
        for key in ["all", "first", "late"]:
            take = {
                "all": place >= 0,
                "first": eligible & (labels == 0),
                "late": eligible & (labels >= 4),
            }[key]
            if not take.any():
                continue
            costs = prices[take].mean(0)
            rates = outcome[take].mean(0)
            for k, tag in enumerate(METHODS):
                for cap in [32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 288, 382]:
                    j = cap - 30
                    fixed.append(
                        dict(
                            task=task,
                            group=key,
                            n=take.sum(),
                            estimator=tag,
                            cap=cap,
                            tokens=costs[j],
                            covered=rates[k, j],
                        )
                    )
                for level_idx, level in enumerate(LEVELS):
                    which = idx[:, k, level_idx]
                    v = outcome[place, k, which].astype(float)
                    c = prices[place, which]
                    cost = c[take].mean()
                    quality = v[take].mean()
                    for rival in ["same", "best"]:
                        q = rates[k] if rival == "same" else rates.max(0)
                        z, i, j, w, keep = frontier(costs, q, cost)
                        mincost = (
                            np.interp(quality, q[keep], costs[keep])
                            if quality <= q[keep[-1]] + 1.0e-10
                            else np.nan
                        )
                        recap = dict(
                            task=task,
                            group=key,
                            n=take.sum(),
                            estimator=tag,
                            level=level,
                            rival=rival,
                            covered=quality,
                            tokens=cost,
                            median=np.median(c[take]),
                            p95=np.quantile(c[take], 0.95),
                            forecast=pred[take, k, level_idx].mean(),
                            static=z,
                            delta=quality - z,
                            low_width=WIDTHS[i],
                            high_width=WIDTHS[j],
                            mix=w,
                            equal_coverage_tokens=mincost,
                            cost_ratio=mincost / cost,
                        )
                        rows.append(recap)
                        if tag == "hot" and key == "all" and level == 0.99:
                            aa = outcome[take] if rival == "best" else outcome[take, k : k + 1]
                            samples = fixed_curve(aa, prices[take], group[take], v[take], c[take])
                            print(
                                name,
                                task,
                                rival,
                                quality,
                                cost,
                                z,
                                mincost,
                                mincost / cost,
                                flush=True,
                            )
                            rec = dict(**recap, feasible=np.isfinite(samples[:, 1]).mean())
                            for h, metric in enumerate(["delta", "saving", "ratio"]):
                                if np.isfinite(samples[:, h]).any():
                                    low, high = np.nanquantile(samples[:, h], [0.025, 0.975])
                                else:
                                    low, high = np.nan, np.nan
                                rec[metric + "_lo"] = low
                                rec[metric + "_hi"] = high
                            diff.append(rec)
    write(f"location_{name}", rows)
    write(f"location_{name}_fixed", fixed)
    write(f"location_{name}_diff", diff)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="main")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("splits", nargs="+")
    a = p.parse_args()
    for split in a.splits:
        if not a.reuse:
            observe(split, a.tag)
        summarize(split)
