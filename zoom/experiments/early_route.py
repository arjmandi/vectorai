"""Exact cost of reproducing full decision addresses when prefix computation can be shared."""

import json
from itertools import product

import numpy as np
import torch

from src.repair_curve import approval, lower

from .common import write
from .inside_paths import HOME, methods, shifted
from .inside_score import CHOICE, readings
from .shortcut_repair import padding
from .shortcut_train import Grade


def options():
    for levels in ((4,), (6,), (8,), (4, 6, 8), ()):
        for pointer, withdraw in product((False, True), repeat=2):
            yield levels, pointer, withdraw, False
    for pointer, withdraw in product((False, True), repeat=2):
        yield (4, 6, 8), pointer, withdraw, True


def front(g, versions, tokens, levels, pointer, withdraw, multi):
    s = g.s
    expected = g.output
    n = len(expected)
    names = [(k, v) for k, v in versions if k in levels and (multi or v == "first")]
    if pointer:
        names.append((0, "prior"))
    if withdraw:
        names.append((0, "withdraw"))
    names.append((12, "teacher"))
    title = (
        ("_".join(map(str, levels)) or "full")
        + ("_all" if multi else "")
        + ("_free" if pointer else "")
        + ("_pass" if withdraw else "")
    )
    values = np.stack([versions[k] for k in names], axis=1)
    cost = tokens[:, None] * np.array([k for k, _ in names])[None]
    allowed = values[:, :, 0] >= 0
    valid = np.all(values[:, :, :3] == expected[s.i, None, :3], axis=2)
    same = np.all(values[:, :, :3] == s.full[:, None, :3], axis=2)
    position = np.argsort(s.x.order, axis=1)
    ptr = np.r_[0, np.cumsum(np.bincount(s.i, minlength=n))]
    choice = np.zeros(len(values), "i")
    alternate = choice.copy()
    exact = np.zeros(n, "i8")
    free = exact.copy()
    assert np.all(np.diff(s.i) >= 0)
    for j in np.flatnonzero(s.asked):
        sl = slice(ptr[j], ptr[j + 1])
        (x, h), (y, u) = approval(
            values[sl, :, 6], valid[sl], cost[sl], position[j, s.j[sl]], allowed[sl]
        )
        choice[sl], alternate[sl] = h, u
        exact[j], free[j] = x, y
    all_cost = 12 * tokens.sum()
    winning = values[np.arange(len(values)), choice]
    out = s.collapse(winning)
    assert np.array_equal(expected[:, :3], out[:, :3])
    curve, order = lower(exact, free)
    points = []
    for f in (0.0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0):
        k = int(n * f)
        release = np.zeros(n, bool)
        release[order[:k]] = True
        z = np.where(release[s.i], alternate, choice)
        view = s.collapse(values[np.arange(len(values)), z])
        changes = np.any(view[:, :3] != expected[:, :3], axis=1).sum()
        assert (view[:, 0] >= 0).all() and changes <= k
        assert cost[np.arange(len(cost)), z].sum() == curve[k]
        points.append(
            dict(
                model=title,
                n=n,
                limit=f,
                permitted=k,
                changed=changes,
                raw=curve[k] / all_cost,
                f1=view[:, 4].mean(),
                hit=view[:, 5].mean(),
            )
        )
    charge = np.min(np.where(same, cost, all_cost + 1), axis=1).sum()
    picked = [names[i] for i in choice]
    return (
        dict(
            model=title,
            free=pointer,
            withdraw=withdraw,
            multi=multi,
            versions=len(names),
            n=n,
            candidates=len(values),
            full=all_cost,
            minimum=exact.sum(),
            raw=curve[0] / all_cost,
            all_calls=charge / all_cost,
            possible_half=int(np.count_nonzero(curve * 2 > all_cost))
            if curve[-1] * 2 <= all_cost
            else -1,
            zero=sum(k == 0 and v == "prior" for k, v in picked),
            lost=sum(v == "withdraw" for k, v in picked),
            **{f"at{k}": sum(d == k for d, v in picked) for k in (4, 6, 8, 12)},
        ),
        points,
    )


def run():
    torch.set_num_threads(2)
    g = Grade()
    tokens, _ = padding(g.s.x.batches)
    settings = json.loads(CHOICE.read_text())

    def translated(v):
        data = g.data.base
        raw = shifted(readings(data, v)[0], data.orig, data.address)
        return g.s.materialize(raw)

    zero = np.full_like(g.s.full, -1.0)
    zero[:, 6] = -1e10
    versions = {
        (0, "withdraw"): zero,
        (0, "prior"): translated(g.data.base.prior),
        (12, "teacher"): g.s.full,
    }
    for k, kind, epoch, _ in methods():
        tag = "first" if settings["first"][str(k)]["kind"] == kind else kind
        versions[k, tag] = translated(np.load(HOME / f"guess-{k}_{kind}_{epoch}.npy"))
    rows = []
    samples = []
    for item in options():
        r, x = front(g, versions, tokens, *item)
        print(r["model"], round(r["raw"], 5), r["possible_half"], flush=True)
        rows.append(r)
        samples.extend(x)
    write("early_route", rows)
    write("early_route_curve", samples)


if __name__ == "__main__":
    run()
