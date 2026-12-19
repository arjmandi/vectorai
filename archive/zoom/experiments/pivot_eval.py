"""Conditional predictions with no supplied passage. An explicitly separate oracle uses one."""

import json
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from .common import write
from .hop_eval import Evidence
from .pivot_choice import PLAN, SHAPES, STEPS, material, solve
from .pivot_fit import K
from .race_panel import CAPS, display
from .volume_data import full, gold, titles
from .word_limits import full_labels

COLUMNS = ["complete", "fraction", "any", "words", "shown", "lost", "empty"]
WIDTHS = (1, 8, 32, 64, 128, 512)


def get_book(j, ids):
    x = full(j)
    y = gold(j)
    e = Evidence(x, y)
    y1 = full_labels(x, y)
    cost = y1["words"][ids]
    hit = y1["hits"][np.arange(e.n)[:, None], ids]
    groups = e.subsets("volume") if j != 37 else {}
    groups.pop("all", None)
    groups.update(corrected=e.aligned, denominator=np.ones(e.n, bool))
    if j != 37:
        groups.update(
            four_visible=groups["hop4"]
            & (np.bitwise_count(np.bitwise_or.reduce(hit[:, :K], axis=1)) == e.needed)
        )
    live = e.aligned & (j != 37)
    return dict(hit=hit, cost=cost, groups=groups, live=live, n=e.n, needed=e.needed, book=j)


def order(scores, total=512):
    if scores.ndim != 2 or scores.shape[1] > total or not np.isfinite(scores).all():
        raise ValueError("Invalid rank inputs")
    t = np.argsort(-scores, axis=1, kind="stable")
    ids = np.broadcast_to(np.arange(total, dtype="i"), (len(scores), total)).copy()
    ids[:, : t.shape[1]] = t
    return ids


def statistics(bits, costs, needed, shown, lost):
    n = np.bitwise_count(bits)
    yes = n == needed
    return dict(
        complete=yes,
        fraction=n / needed,
        any=n > 0,
        words=costs,
        shown=shown,
        lost=lost,
        empty=costs == 0,
    )


def counts(idx, hit, cost, needed, widths=WIDTHS):
    b = np.bitwise_or.accumulate(np.take_along_axis(hit, idx, axis=1), axis=1)
    w = np.take_along_axis(cost, idx, axis=1).cumsum(1)
    pos = np.array(widths) - 1
    shape = (len(hit), len(widths))
    return statistics(
        b[:, pos], w[:, pos], needed[:, None], np.broadcast_to(widths, shape), np.zeros(shape, int)
    )


def words(idx, hit, cost, needed, mode):
    rank = np.empty_like(idx)
    rank[np.arange(len(idx))[:, None], idx] = np.arange(idx.shape[1], 0, -1)
    show = display(rank, cost, mode)
    drop = np.zeros(show.shape[:2], int)
    drop[:, 1:] = (show[:, :-1] & ~show[:, 1:]).sum(-1)
    if drop.any():
        raise ArithmeticError("Locked prefix was broken")
    bits = np.bitwise_or.reduce(hit[:, None, :] * show, axis=2)
    return statistics(bits, (cost[:, None, :] * show).sum(2), needed[:, None], show.sum(2), drop)


def records(meta, method, measure, mode, cap, eligible=None):
    j = meta["book"]
    for tag, mask in meta["groups"].items():
        if eligible is not None:
            mask = mask & eligible
        if not mask.any():
            continue
        vals = {}
        for name, y in measure.items():
            if name in ("complete", "fraction", "any") and tag == "denominator":
                y = y * meta["live"][:, None]
            vals[name] = y[mask].mean(0)
        for k, b in enumerate(cap):
            row = dict(book=j, subset=tag, mode=mode, method=method, cap=b, n=mask.sum())
            yield dict(**row, **{name: x[k] for name, x in vals.items()})


def supplied(hit, cost, need, prior, conditional, rule, width=K):
    # Every occurrence that is marked in the prefix is used as an anchor in turn.
    # Average within questions, not within lists of anchors.
    ix, starts = np.nonzero(hit[:, :width])
    freq = np.bincount(ix, minlength=len(hit))
    base = prior[ix, :width].astype("d")
    extra = conditional[ix, starts, :width].astype("d")
    v = base + rule["gain"] * (extra - base)
    for name, val in (("forced_independent", base), ("forced_link", v)):
        val[np.arange(len(ix)), starts] = np.inf
        idx = np.argsort(-val, axis=1, kind="stable")
        assert np.array_equal(idx[:, 0], starts)
        raw = counts(idx, hit[ix], cost[ix], need[ix], (1, 8, 32))
        a = {}
        for key, x in raw.items():
            values = np.zeros((len(hit), x.shape[1]))
            np.add.at(values, ix, x)
            a[key] = values / np.maximum(1, freq[:, None])
        yield name, a, freq > 0


def rules(cfg):
    chosen = cfg["chosen"]
    cases = {"policy": chosen, **cfg["controls"]}
    for m in SHAPES:
        cases["matched_" + m] = dict(chosen, model=m, count="predicted")
    for mode in ("unary", "given", "all"):
        cases["matched_" + mode] = dict(chosen, mode=mode)
    for c in ("four", "uniform"):
        cases["matched_" + c] = dict(chosen, count=c, model="round_0")
    groups = defaultdict(list)
    for key, v in cases.items():
        groups[v["mode"], v["gain"], v["power"], K].append((key, v["count"], v["model"]))
    for k in (32, 64):
        groups[chosen["mode"], chosen["gain"], chosen["power"], k].append(
            (f"width_{k}", chosen["count"], chosen["model"])
        )
    return groups


def predictions(cfg, x):
    ordered = {"direct": order(x["prior"])}
    for (mode, gain, power, k), plans in rules(cfg).items():
        start = time.perf_counter()
        exact = any(m in ("joint", "per_size") for _, _, m in plans)
        steps = tuple(
            sorted({0, *[int(m.split("_")[1]) for _, _, m in plans if m.startswith("round_")]})
        )
        assert set(steps).issubset(STEPS)
        options = solve(
            x["prior"][:, :k], x[mode][:, :k, :k], x["shape"], gain, power, exact=exact, steps=steps
        )
        for tag, law, m in plans:
            ordered[tag] = order(options[law, m])
        print(mode, gain, power, k, len(plans), round(time.perf_counter() - start, 3), flush=True)
    return ordered


def contrast(sets, names):
    if sets == "supplied":
        return [("forced_link", "forced_independent")]
    pairs = [("policy", name) for name in names if name != "policy"]
    pairs.extend((name, "direct") for name in names if name != "direct" and name != "policy")
    pairs.extend(
        (name, "matched_round_0")
        for name in ("matched_joint", "matched_per_size", "matched_round_1", "matched_round_8")
    )
    return pairs


def report(rows, part):
    name = f"pivot_{part}"
    write(name + "_books", rows)
    df = pd.DataFrame(rows)
    means = []
    diff = []
    rng = np.random.default_rng(358352)
    for (mode, sub, b), s in df.groupby(["mode", "subset", "cap"]):
        keys = dict(mode=mode, subset=sub, cap=b)
        frames = {}
        for method, group in s.groupby("method"):
            f = group.sort_values("book")
            frames[method] = f
            means.append(
                dict(
                    **keys,
                    method=method,
                    n=f.n.sum(),
                    titles=len(f),
                    **{c: np.average(f[c], weights=f.n) for c in COLUMNS},
                    **{"macro_" + c: f[c].mean() for c in COLUMNS},
                )
            )
        if sub not in (
            "primary",
            "distant",
            "hop4",
            "hop1",
            "corrected",
            "denominator",
            "four_visible",
            "strict",
        ) or (mode == "count" and b > 32):
            continue
        a = next(iter(frames.values()))
        n = len(a)
        u = rng.multinomial(n, np.full(n, 1 / n), 5000) / n
        wi = u * a.n.to_numpy()
        weights = wi / wi.sum(1, keepdims=True)
        for tag, ref in contrast(mode, list(frames)):
            f = frames[tag]
            g = frames[ref]
            assert np.array_equal(f[["book", "n"]], g[["book", "n"]])
            delta = f[COLUMNS[:2]].to_numpy() - g[COLUMNS[:2]].to_numpy()
            point = np.average(delta, axis=0, weights=f.n)
            low, h = np.quantile(weights @ delta, [0.025, 0.975], axis=0)
            lo, hi = np.quantile(u @ delta, [0.025, 0.975], axis=0)
            for i, metric in enumerate(COLUMNS[:2]):
                diff.append(
                    dict(
                        **keys,
                        method=tag,
                        base=ref,
                        metric=metric,
                        n=f.n.sum(),
                        titles=len(f),
                        value=point[i],
                        lo=low[i],
                        hi=h[i],
                        macro=delta[:, i].mean(),
                        macro_lo=lo[i],
                        macro_hi=hi[i],
                    )
                )
    write(name, means)
    write(name + "_diff", diff)


def evaluate(part):
    cfg = json.loads(PLAN.read_text())
    x = material(part)
    orders = predictions(cfg, x)
    start = 0
    rows = []
    for j in titles(part):
        n = len(gold(j)["target"])
        ix = slice(start, start + n)
        meta = get_book(j, x["ids"][ix])
        args = (meta["hit"], meta["cost"], meta["needed"])
        for name, ids in orders.items():
            rows.extend(records(meta, name, counts(ids[ix], *args), "count", WIDTHS))
            for mode in ("nested", "single"):
                rows.extend(records(meta, name, words(ids[ix], *args, mode), mode, CAPS[mode][0]))
        rule = cfg["chosen"]
        for name, raw, eligible in supplied(*args, x["prior"][ix], x[rule["mode"]][ix], rule):
            rows.extend(records(meta, name, raw, "supplied", (1, 8, 32), eligible))
        start += n
    assert start == len(x["prior"])
    report(rows, part)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        assert part in ("val", "test")
        evaluate(part)
