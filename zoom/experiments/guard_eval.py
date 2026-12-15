"""Frozen gates on identical cached scores and a pointwise check on the off-list evidence."""

import argparse
import json
from dataclasses import replace

import numpy as np

from src.data import OUT, RESULTS
from src.duet import Rule, complete, resolve
from src.guard import protected
from src.inspection_pairs import Policy, full, inspect

from .beam_policy import paired
from .common import write
from .duet_scores import PRICE, Panel

METHODS = (
    "beam2",
    "beam1",
    "lead_high",
    "small_high",
    "verify_high",
    "both_strict",
    "both_wide",
    "protected",
    "earlier",
)


def settings():
    first = json.loads((OUT / "beam_rule.json").read_text())
    current = Rule(**json.loads((OUT / "duet_train.json").read_text())[0]["both_strict"]["config"])
    return first, Policy(**first["verify_high"]["config"]), current


def route(method, prior, width, small, big, settings):
    configs, early, policy = settings
    n, k = prior.shape
    ids = np.arange(n)
    if method in ("beam1", "beam2"):
        return np.full(n, k), method
    if method in ("protected", "earlier"):
        out = protected(
            prior,
            width,
            small,
            big,
            early,
            policy,
            order="current" if method == "protected" else "earlier",
        )
        return out.choice, "beam2"
    if method in ("both_strict", "both_wide"):
        if method == "both_wide":
            policy = replace(policy, base="beam2")
        return resolve(prior, width, small, big, policy).selected, policy.base
    opt = configs[method]
    args = opt["config"]
    if opt["family"] == "verify":
        select = inspect(prior, width, big, Policy(**args)).choice
        return select, "beam2"
    gap = prior[:, 0] - prior[:, 1]
    sel = np.zeros(n, int)
    if opt["family"] == "lead":
        need = ids[gap < args["cut"]]
        for direction in range(1 + int(args["kind"] == "reverse")):
            if len(need):
                obs = big(need, np.zeros(len(need), int), np.full(len(need), direction))
                need = need[obs < args["limit"]]
        sel[need] = k
    elif opt["family"] == "small":
        which = gap < args["limit"]
        i, j = np.where(which[:, None] & (np.arange(k)[None, :] < width[:, None]))
        adj = np.full_like(prior, -np.inf)
        if len(i):
            adj[i, j] = prior[i, j] + small(i, j)
            best = np.argsort(-adj[which], axis=1, kind="stable")
            lead = adj[ids[which], best[:, 0]] - adj[ids[which], best[:, 1]]
            sel[which] = np.where(lead < args["cut"], k, best[:, 0])
    elif opt["family"] == "gap":
        sel[gap < args["cut"]] = k
    else:
        raise ValueError(method)
    return sel, args["base"]


def replay(d, method, params):
    idx = d.i[d.eligible]
    little = np.zeros_like(d.small, bool)
    large = np.zeros_like(d.common, bool)

    def tiny(i, j):
        assert not little[idx[i], j].any()
        little[idx[i], j] = True
        return d.small[idx[i], j]

    def big(i, j, t):
        assert not large[idx[i], j, t].any()
        large[idx[i], j, t] = True
        return d.obs[idx[i], j, t]

    chosen = np.zeros(len(d.i), int)
    chosen[idx], base = route(method, d.prior[idx], d.width[idx], tiny, big, params)
    asked = chosen == 4
    if method in ("protected", "earlier"):
        _, a, b = params
        y = complete(d.prior, d.width, d.small, d.obs, b)
        yes = full(d.prior, d.width, d.obs, a)
        truth = np.where(yes == 4, 4, y)
        assert np.array_equal(chosen[idx], truth[idx])
    work = d.combine(chosen, asked, large, little.sum(1), base)
    seen = large & asked[:, None, None] & d.common
    if base == "beam1":
        heads = np.stack([d.ids[:, :, 0], d.ids[:, :, 1]], axis=2)
        seen &= heads == d.head[:, None, None]
    cost = (seen * d.bytes).sum((1, 2))
    tokens = work.tokens - cost
    inputs = work.inputs - seen.sum((1, 2))
    small_tokens = (little * d.tiny).sum(1)
    records = np.stack((inputs, tokens, work.small, small_tokens, asked), axis=-1).astype(int)
    return work.ids, records, cost


def run(split, root="guard"):
    params = settings()
    d = Panel(split)
    rows = []
    pairs = {}
    saved = {}
    costs = {}
    mask = ~d.limit
    previous = None
    for name in METHODS:
        selected, c, repeat = replay(d, name, params)
        hits = d.compare(selected)
        correct = (hits == 2).astype(int)
        pairs[name] = correct
        saved[name] = selected
        costs[name] = c
        price = c[:, 1] + c[:, 3] * PRICE
        if name == "verify_high":
            previous = correct
        if name in ("protected", "earlier"):
            assert (correct[mask] >= previous[mask]).all()
        before = previous if previous is not None else pairs["beam2"]
        rows.append(
            dict(
                method=name,
                n=len(hits),
                correct=correct.sum(),
                em=correct.mean(),
                recall=hits.mean() / 2,
                calls=c[:, 0].mean(),
                tokens=c[:, 1].mean(),
                reused=repeat.mean(),
                tiny=c[:, 2].mean(),
                tiny_tokens=c[:, 3].mean(),
                price=price.mean(),
                ratio=d.full_tokens.mean() / price.mean(),
                outside=c[:, 4].mean(),
                zeros=(c[:, 0] == 0).mean(),
                tail=mask.sum(),
                tail_hits=correct[mask].sum(),
                tail_rescued=(correct[mask] > before[mask]).sum(),
                tail_lost=(correct[mask] < before[mask]).sum(),
                tail_search=c[mask, 4].sum(),
                changes=np.sum((np.sort(selected, axis=1) != np.sort(d.beam2, axis=1)).any(1)),
                **paired(correct - pairs["beam2"]),
            )
        )
    assert np.array_equal(saved["earlier"], saved["protected"])
    if split == "test":
        f = np.load(RESULTS / f"beam_rule_{split}.npz")
        for key in ["verify_high", "beam1", "beam2", "lead_high", "small_high"]:
            assert np.array_equal(saved[key], f["ids"][f["method"].tolist().index(key)])
    tag = root + "_" + split
    write(tag, rows)
    diffs = [
        dict(method=k, baseline=m, **paired(x - y))
        for k, x in pairs.items()
        for m, y in pairs.items()
        if k != m
    ]
    write(tag + "_diff", diffs)
    np.savez_compressed(
        RESULTS / (tag + ".npz"),
        method=METHODS,
        ids=np.asarray(list(saved.values())),
        costs=np.asarray(list(costs.values())),
    )
    for a in rows:
        print(a["method"], a["correct"], a["tail_hits"], round(a["price"], 2), round(a["ratio"], 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["tune", "test"])
    a = p.parse_args()
    run(a.split)
