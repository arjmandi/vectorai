"""Choose conditional evidence on eight development volumes, always hiding the anchor."""

import json
import time
from itertools import product

import numpy as np
from scipy.special import softmax

from src.pivot_law import balance, geometric, prepare

from .common import write
from .pivot_fit import MODES, SAVE, K, path
from .volume_data import full, gold, titles
from .word_limits import full_labels

PLAN = SAVE / "policy.json"
STEPS = (0, 1, 2, 4, 8)
COUNT = ("predicted", "uniform", "four")
GAINS = (0.5, 1.0, 1.5)
POWERS = (0.6, 1.0, 1.5)
CONTROLS = ("first", "add", "pair", "symmetric")
SHAPES = (*CONTROLS, *(f"round_{k}" for k in STEPS), "joint", "per_size")


def quantity(c, law):
    if law == "predicted":
        return c
    if law == "uniform":
        return np.full_like(c, 0.25)
    if law == "four":
        return np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), c.shape)
    raise ValueError(law)


def direct(x, z, gain, power):
    n, m = x.shape
    d = z.astype("d").copy()
    i = np.arange(m)
    d[:, i, i] = x
    y = power * (x[:, None, :] + gain * (d - x[:, None, :]))
    prior = softmax(power * x.astype("d"), axis=1)
    first = y[:, 0, :].copy()
    first[:, 0] = first.max(1) + 1
    add = np.einsum("na,nab->nb", prior, y)
    pair = power * x[:, :, None] + y
    pair[:, i, i] = -np.inf
    sym = (pair + pair.transpose(0, 2, 1)) * 0.5
    return dict(
        first=first,
        add=add,
        pair=np.logaddexp.reduce(pair, axis=1),
        symmetric=np.logaddexp.reduce(sym, axis=1),
    )


def solve_batch(x, z, shape, gain, power, laws=COUNT, steps=STEPS, include=True, exact=True):
    w, v = prepare(x, z, gain, power)
    one = w / w.sum(1, keepdims=True)
    results = {}
    for law in laws:
        c = quantity(shape, law)
        for t in steps:
            results[law, f"round_{t}"] = one * c[:, :1]
        if exact:
            for name in ("joint", "per_size"):
                results[law, name] = one * c[:, :1]
    if include:
        for name, value in direct(x, z, gain, power).items():
            results["predicted", name] = value
    for r in range(2, 5):
        a = balance(w, v, r, steps)
        if exact:
            g = geometric(a.coef, v, r)
        for law in laws:
            m = quantity(shape, law)[:, r - 1 : r]
            for j, t in enumerate(steps):
                results[law, f"round_{t}"] += m * a.law[:, j]
            if exact:
                results[law, "joint"] += m * g
                results[law, "per_size"] += m * g / g.sum(1, keepdims=True)
    return results


def solve(x, z, shape, gain, power, **kw):
    active = []
    for base in range(0, len(x), 64):
        t = slice(base, base + 64)
        active.append(solve_batch(x[t], z[t], shape[t], gain, power, **kw))
    return {k: np.vstack([a[k] for a in active]) for k in active[0]}


def material(split, k=K):
    bank = {name: [] for name in ("ids", "prior", "shape", *MODES)}
    for j in titles(split):
        with np.load(path(j)) as a:
            for name in bank:
                item = a[name]
                bank[name].append(item[:, :k, :k] if name in MODES else item)
    return {key: np.concatenate(stack) for key, stack in bank.items()}


def truth(split):
    tags = []
    for j in titles(split):
        data = full(j)
        ref = gold(j)
        y = full_labels(data, ref)
        with np.load(path(j)) as a:
            ids = a["ids"]
        assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
        markers = y["hits"][np.arange(len(ids))[:, None], ids]
        eligible = np.array([all(ref["aligned"][k] for k in row) for row in ref["target"]])
        tags.append((markers, y["needed"], eligible))
    return tuple(np.concatenate(g) for g in zip(*tags, strict=True))


def quality(labels, value):
    raw, r, ok = labels
    idx = np.argsort(-value, axis=1, kind="stable")[:, :32]
    bits = np.take_along_axis(raw, idx, axis=1)
    q = {}
    for k in (8, 32):
        frac = np.bitwise_count(np.bitwise_or.reduce(bits[:, :k], axis=1)) / r
        for group, mask in [("all", ok), ("four", ok & (r == 4))]:
            q[f"{group}_{k}"] = (frac[mask] == 1).mean()
            q[f"{group}_partial_{k}"] = frac[mask].mean()
    q["objective"] = 0.5 * (
        q["all_32"] + q["four_32"] + 0.5 * (q["all_partial_32"] + q["four_partial_32"])
    )
    return q


def policy(key, kind, gain, power):
    law, name = key
    return dict(mode=kind, gain=gain, power=power, count=law, model=name)


def rank(row):
    return (
        -row["objective"],
        SHAPES.index(row["model"]),
        MODES.index(row["mode"]),
        COUNT.index(row["count"]),
        row["gain"],
        row["power"],
    )


def select():
    x = material("val")
    labels = truth("val")
    baseline = quality(labels, x["prior"])
    print("base", baseline, flush=True)
    rows = []
    for name, gain, power in product(MODES, GAINS, POWERS):
        start = time.perf_counter()
        values = solve(x["prior"][:, :K], x[name], x["shape"], gain, power)
        for key, z in values.items():
            rows.append(dict(**policy(key, name, gain, power), **quality(labels, z)))
        print(
            name,
            gain,
            power,
            round(time.perf_counter() - start, 3),
            round(min(rows, key=rank)["objective"], 6),
            flush=True,
        )
    write("pivot_choice", rows)
    chosen = min(rows, key=rank)
    family = {}
    for name in MODES:
        family["by_" + name] = min([x for x in rows if x["mode"] == name], key=rank)
    for name in SHAPES:
        family["kind_" + name] = min([x for x in rows if x["model"] == name], key=rank)
    eligible = [
        r for r in rows if r["mode"] in ("link", "all") and r["model"] in ("joint", "per_size")
    ]
    family["geometric"] = min(eligible, key=rank)
    selected = dict(chosen=chosen, baseline=baseline, controls=family)
    PLAN.write_text(json.dumps(selected, indent=2) + "\n")
    print(chosen, flush=True)


if __name__ == "__main__":
    select()
