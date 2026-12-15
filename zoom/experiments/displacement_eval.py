"""Grade the frozen choices and re-solve static frontiers inside paired whole-article draws."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.displacement_bids import (
    AIMS,
    FAMILIES,
    SCREENS,
    paid_request,
    resolve,
)
from src.finish_estimates import Titles
from src.recovery import WIDTHS, norm

from .common import write
from .displacement_fit import RUNS, scores
from .displacement_screen import Replay, chosen
from .reopening_compare import hull

BASED = ("f1", "hit", "late", "hard")
OUTCOMES = (*BASED, "em", "supported", "match", "tokens", "calls")
PRIMARY = [f"integral_{aim}{suffix}" for aim in AIMS for suffix in ("", "_128")]
FEATURES = ("tokens", "calls", "w", "mask", "rank", "level", "choice")


def decisions(x, cfg):
    w, y, active, view, costs, calls = x.payment(cfg)
    j, h = resolve(x.c, w, active, view, cfg.rule)
    selection = y.copy()
    selected = active[x.c.r, j]
    selection[selected] = x.full[x.c.r[selected], j[selected]]
    return costs, calls, w, active, j, h, selection


def callback(x, cfg, record):
    """Log the allowed requests. The callback never chooses an address or reads a label."""
    total = np.zeros_like(x.c.costs)
    fees, count, opening, mask, rank, level, reply = record
    for g in x.blocks:
        a = {name: v[g] for name, v in x.a.a.items()}

        def read(i, j, w, g=g):
            row = g[i]
            np.add.at(total, (row, j, w - 1), 1)
            y = x.a.raw[row, j, w - 1]
            return y[:, :5], y[:, 6]

        result = paid_request(a, cfg, x.loaded, read)
        for actual, ref in zip(
            result, (opening, mask, rank, level, reply, count, fees), strict=True
        ):
            np.testing.assert_array_equal(actual, ref[g])
        if fees[g].sum() > cfg.cap * len(g):
            raise ArithmeticError("Overspent")
    assert total.max() <= 1
    np.testing.assert_array_equal((total * x.c.costs).sum((1, 2)), fees)
    return dict(
        blocks=len(x.blocks),
        purchases=total.sum(),
        tokens=fees.sum(),
        individual=int(np.count_nonzero(count)),
        repeat=int(np.sum((opening > 0) & mask[x.c.r, x.c.first])),
    )


def metrics(x, j, w, tokens, calls):
    v = x.a.outcome(j, w)
    r = x.c.r
    xy = x.a.raw[r, j, np.maximum(0, w - 1), :2]
    xy[w == 0] = np.stack([x.c.a[k][r, j] for k in ("starts", "ends")], axis=1)[w == 0]
    copy = (x.winner == j) & (xy == x.full[r, x.winner, :2]).all(1)
    f = v[:, 1]
    return np.column_stack(
        (f, v[:, 2], f * x.a.late, f * x.a.hard, v[:, 0], v[:, 3], copy, tokens, calls)
    )


def static(x):
    c = x.c
    none = np.zeros(c.n, "i")
    yield "only", metrics(x, c.first, none, none, none)
    for h, width in enumerate(WIDTHS, 1):
        widths = np.where(c.a["lengths"] <= width, 4, h)
        i, j = np.indices(widths.shape)
        price = c.costs[i, j, widths - 1]
        rate = norm(x.a.raw[i, j, widths - 1, :5])
        for r, (z, u, _, shift) in enumerate(SCREENS):
            score = c.a["prior"] + z * rate + u * c.a["head"][:, :, 2] + shift * (c.rank >= 3)
            for name, positions in (("retrieval", j), ("locator", c.rank)):
                for depth in range(1, 9):
                    use = positions < depth
                    y = np.where(use, score, -np.inf).argmax(1)
                    fees = (price * use).sum(1)
                    key = f"{name}_{depth}_{h}_{r}"
                    yield key, metrics(x, y, widths[c.r, y], fees, np.full(c.n, depth))


def summary(x, v):
    out = dict(zip(OUTCOMES, v.mean(0), strict=True))
    for k in ("hard", "late"):
        out[k] /= getattr(x.a, k).mean()
    return out


def draw(a, perm, game):
    values = np.stack(list(game.values()), axis=1)
    size = values.shape[1:]
    v = perm.means(values.reshape(len(a.cluster), -1)).reshape(-1, *size)
    for k in ("late", "hard"):
        count = perm.means(getattr(a, k))[:, None]
        j = OUTCOMES.index(k)
        v[:, :, j] = np.divide(
            v[:, :, j], count, out=np.full_like(v[:, :, j], np.nan), where=count > 0
        )
    return {key: v[:, :, i] for i, key in enumerate(OUTCOMES)}


def interval(a, b):
    d = a - b
    p = np.nanquantile(d[1:], [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4])
    return dict(
        value=a[0],
        reference=b[0],
        diff=d[0],
        lo=p[0],
        hi=p[1],
        low4=p[2],
        high4=p[3],
        valid=int(np.isfinite(d[1:]).sum()),
    )


def contrasts(keys, sample):
    names = list(keys)
    for k in PRIMARY:
        rivals = ["full", *[n for n in names if n.startswith(k + "_use_")]]
        for x in FAMILIES:
            if x != "integral":
                rivals.append(k.replace("integral", x))
        for ref in dict.fromkeys(rivals):
            for outcome, values in sample.items():
                yield dict(
                    name=k,
                    comparator=ref,
                    metric=outcome,
                    **interval(values[:, names.index(k)], values[:, names.index(ref)]),
                )


def frontiers(results, simple, allocation):
    names = list(results)
    fixed = list(simple)
    a = np.ones(len(simple), bool)
    for tag in ("tokens", "calls"):
        price = allocation[0][tag]
        fixed_prices = allocation[1][tag]
        for metric in ("f1", "hit", "hard", "late", "match"):
            val, info = hull(True, fixed_prices, allocation[1][metric], price, a)
            for j, (left, right, w) in enumerate(info):
                yield dict(
                    name=names[j],
                    metric=metric,
                    unit=tag,
                    budget=price[0, j],
                    a=fixed[left],
                    b=fixed[right],
                    weight=w,
                    **interval(allocation[0][metric][:, j], val[:, j]),
                )


def diagnostics(x, cfg, data):
    _, _, w, mask, j, h, y = data
    g, obs, *_ = scores(x.c, x.a, w)
    first = g.v
    value = g.value(mask)
    actual = x.a.outcome(j, h)
    paid = (0.8 * actual[:, 1] + 0.2) * actual[:, 2]
    pred = x.forecast(cfg, w, obs)
    price = g.price(RUNS[cfg.task])
    guess = pred[0] - pred[1]
    ok = np.ones_like(mask)
    ok[x.c.r, x.c.first] = w < 4
    price_bad = np.sum(price[mask] < -1e-10)
    path_end = g.field(RUNS[cfg.task])[0] - g.v
    change = RUNS[cfg.task] * guess.sum(1)
    return dict(
        n=x.n,
        opening=first.mean(),
        fill=value.mean(),
        final=paid.mean(),
        gain=(paid > first + 1e-7).sum(),
        hurt=(paid < first - 1e-7).sum(),
        win=(value > first + 1e-7).sum(),
        lose=(value < first - 1e-7).sum(),
        relevant=int(ok.sum()),
        chosen=int(mask.sum()),
        bad=price_bad,
        useful=(price[mask] > 1e-10).sum(),
        mean_abs=np.mean(abs(guess[ok] - price[ok])),
        estimated_abs=np.mean(abs(change - path_end)),
        drift=change.mean() - path_end.mean(),
    )


def grade(split):
    if split not in ("check", "test", "adv"):
        raise ValueError("Check replay population")
    mapping, options = chosen()
    x = Replay(split)
    fixed = dict(static(x))
    full = fixed["retrieval_8_4_0"]
    np.testing.assert_allclose(full[:, 0], x.a.baseline()[:, 1], rtol=0, atol=0)
    assert np.all(full[:, 6]) and len(fixed) == 129
    labels = {"full": full}
    reports = {
        "full": dict(
            plan="all eight",
            cap="",
            tokens=full[:, 7].mean(),
            calls=8,
            second=0,
            reread=0,
            free=0,
            first=full[:, 7].mean(),
        )
    }
    audit, errors = [], []
    per = {}
    outputs = {}
    for key, cfg in options.items():
        data = decisions(x, cfg)
        costs, calls, w, mask, j, h, y = data
        per[key] = metrics(x, j, h, costs, calls)
        tmask = mask[x.c.r, x.c.first]
        reports[key] = dict(
            plan=key,
            cap=cfg.cap,
            tokens=costs.mean(),
            calls=calls.mean(),
            second=mask.sum(1).mean(),
            reread=((w > 0) & tmask).mean(),
            free=np.mean(calls == 0),
            first=x.c.front[x.c.r, w].mean(),
        )
        if key in {mapping[k] for k in PRIMARY}:
            audit.append(dict(plan=key, **callback(x, cfg, data)))
            errors.append(dict(plan=key, **diagnostics(x, cfg, data)))
            outputs[key] = np.column_stack((w, mask, j, h, costs, calls, per[key][:, :7]))
    labels.update({name: per[k] for name, k in mapping.items()})
    info = []
    for name, val in labels.items():
        item = reports[mapping.get(name, "full")]
        out = summary(x, val)
        floors = [out[k] >= x.bench[k] - 0.01 - 1e-12 for k in BASED]
        choose = val[:, 0] - full[:, 0]
        info.append(
            dict(
                name=name,
                **(item | out),
                ordinary=all(floors[:2]),
                protected=all(floors),
                better=(choose > 1e-7).sum(),
                worse=(choose < -1e-7).sum(),
            )
        )
    tag = "displacement_" + split
    write(tag, info)
    write(tag + "_audit", audit)
    write(tag + "_cost", errors)
    write(tag + "_fixed", [dict(name=k, **summary(x, v)) for k, v in fixed.items()])
    np.savez_compressed(RESULTS / (tag + "_details.npz"), **outputs)
    draws = Titles(x.a.cluster, n=5000, seed=37991)
    main = draw(x.a, draws, labels)
    controls = draw(x.a, draws, fixed)
    write(tag + "_pairs", list(contrasts(labels, main)))
    write(tag + "_front", list(frontiers(labels, fixed, (main, controls))))
    print(split, x.n, x.a.hard.sum(), x.a.late.sum(), flush=True)
    view = pd.DataFrame(info)
    print(
        view[view.name.isin(["full", *PRIMARY])][
            ["name", "calls", "tokens", "f1", "hit", "late", "hard", "ordinary", "protected"]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    for key in sys.argv[1:]:
        grade(key)
