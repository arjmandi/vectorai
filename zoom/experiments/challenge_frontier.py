"""Strong static counterfactuals after seeing scores, including the same free pointer proposals."""

import argparse
import json

import numpy as np
from scipy.optimize import linprog

from src.competition import Competition
from src.data import OUT, RESULTS

from .challenge import LABELS, Panel, utility
from .common import write
from .location import frontier


def counterfactuals(panel):
    yield from panel.static()
    t = panel.t
    opts = json.loads((OUT / f"competition_{panel.tag}.json").read_text())
    seen = set()
    for name, cfg in opts.items():
        key = tuple(cfg.values())
        if key in seen:
            continue
        seen.add(key)
        rule = Competition(**cfg)
        b, k = rule.proposals(t.p, panel.evidence, panel.confidence)
        loss = rule.loss(t.o[:, :, 2], t.o[:, :, 3])
        order, price = panel.ordered(b)
        full = np.take_along_axis(b + loss, order, axis=1)
        for depth in range(9):
            actions = np.column_stack([k, full[:, :depth]])
            which = actions.argmax(1)
            w = np.where(which < 8, which, order[t.i, which - 8])
            y = utility(
                t,
                w,
                panel.pointers,
                panel.answers,
                which < 8,
                np.full(len(t.i), depth),
                price[:, depth],
            )
            yield f"{name}/fixed{depth}", y


def costs(x, a, b, goals):
    # Minimum fractional cost of simultaneous answer, source, and optional late accuracy.
    q = x[:, goals]
    target = np.asarray(a)[goals]
    res = linprog(
        x[:, b],
        A_ub=-q.T,
        b_ub=-target,
        A_eq=np.ones((1, len(q))),
        b_eq=[1.0],
        bounds=(0, None),
        method="highs",
    )
    if not res.success:
        return np.nan, [], []
    at = np.flatnonzero(res.x > 1.0e-9)
    return res.fun, at.tolist(), res.x[at].tolist()


def grouped(raw, groups, late):
    z = np.vstack([np.bincount(groups, weights=v) for v in raw.T]).T
    return np.column_stack([z, np.bincount(groups, weights=raw[:, 2] * late)])


def evaluation(panel, iterations):
    t = panel.t
    name = f"frontier_{panel.tag}_{panel.split}"
    _, idx = np.unique(t.cluster, return_inverse=True)
    ct = np.bincount(idx)
    late = getattr(panel, "late", t.hit[:, 4:].any(1))
    late_ct = np.bincount(idx, weights=late)
    stats = []
    keys = []
    for k, v in counterfactuals(panel):
        keys.append(k)
        stats.append(grouped(v, idx, late))
    totals = np.stack(stats, 1)
    all_values = totals.sum(0) / len(t.i)
    all_values[:, -1] = totals[:, :, -1].sum(0) / late.sum()
    metrics = LABELS + ["late_hit"]
    write(
        name + "_fixed",
        [
            dict(strategy=key, **dict(zip(metrics, row, strict=True)))
            for key, row in zip(keys, all_values, strict=True)
        ],
    )
    raw = np.load(RESULTS / f"competition_{panel.tag}_{panel.split}.npz")
    assert np.array_equal(raw["rows"], t.rows)
    choices = [
        "joint_0.0",
        "joint_0.005",
        "joint_0.01",
        "joint_0.015",
        "prior_0.0",
        "mixed_0.0",
        "mixed_0.01",
        "direct_0.0",
        "direct_0.01",
        "two-1.7",
    ]
    choices = [v for v in choices if v in raw]
    answer = np.stack([grouped(raw[k], idx, late) for k in choices], 1)
    actual = answer.sum(0) / len(t.i)
    actual[:, -1] = answer[:, :, -1].sum(0) / late.sum()
    ceilings = []
    price = []
    for j, key in enumerate(choices):
        row = actual[j]
        for c in [4, 5]:
            order = np.argsort(all_values[:, c], kind="stable")
            for m in [1, 2, 3, 8]:
                points = all_values[order]
                q, x, y, w, _ = frontier(points[:, c], points[:, m], row[c])
                ceilings.append(
                    dict(
                        method=key,
                        price=metrics[c],
                        metric=metrics[m],
                        mean=row[c],
                        adaptive=row[m],
                        static=q,
                        delta=row[m] - q,
                        a=keys[order[x]],
                        b=keys[order[y]],
                        fraction=w,
                    )
                )
            target = raw["fixed8"].mean(0)
            for tag, margins, goals in [
                ("at_same", row, [1, 2]),
                ("with_late", row, [1, 2, 8]),
                ("at_exhaustive", target, [1, 2]),
                ("one_point", target - 0.01, [1, 2]),
            ]:
                low, competitors, p = costs(all_values, margins, c, goals)
                accept = bool(np.all(row[goals] + 1.0e-12 >= margins[goals]))
                price.append(
                    dict(
                        method=key,
                        price=metrics[c],
                        target=tag,
                        meets=accept,
                        minimum=low,
                        adaptive=row[c],
                        ratio=low / row[c] if accept else np.nan,
                        keys="|".join(keys[v] for v in competitors),
                        probs="|".join(map(str, p)),
                    )
                )
    # At equal reads each static choice has integer fixed depth. Rebuild the
    # most favorable frontier in every resample before computing the difference.
    positions = all_values[:, 4].round().astype(int)
    assert np.allclose(positions, all_values[:, 4])
    pos = [np.flatnonzero(positions == j) for j in range(9)]
    assert all(len(v) for v in pos)
    rng = np.random.default_rng(86421)
    draw = rng.multinomial(len(ct), np.full(len(ct), 1 / len(ct)), size=iterations).astype("d")
    n = draw @ ct
    timing = (draw @ answer[:, :, 4]) / n[:, None]
    pairs = []
    for m in [1, 2, 3, 8]:
        marginal = draw @ totals[:, :, m]
        den = draw @ late_ct if m == 8 else n
        valid = den > 0
        target = (draw @ answer[:, :, m])[valid] / den[valid, None]
        work = timing[valid]
        best = np.stack([marginal[:, ix].max(1) for ix in pos], 1)[valid] / den[valid, None]
        static = np.zeros_like(target)
        for k in range(9):
            static = np.maximum(static, np.where(work >= k, best[:, k : k + 1], 0))
            for j in range(k + 1, 9):
                prob = (work - k) / (j - k)
                mixed = best[:, k : k + 1] + prob * (best[:, j : j + 1] - best[:, k : k + 1])
                static = np.maximum(static, np.where((work >= k) & (work <= j), mixed, 0))
        values = target - static
        for j, key in enumerate(choices):
            record = next(
                r
                for r in ceilings
                if r["price"] == "reads" and r["method"] == key and r["metric"] == metrics[m]
            )
            lo, hi = np.quantile(values[:, j], [0.025, 0.975])
            pairs.append(dict(**record, lo=lo, hi=hi, replicates=valid.sum()))
            if m == 1:
                print(
                    name,
                    key,
                    *[round(record[k], 5) for k in ["mean", "adaptive", "static", "delta"]],
                    round(lo, 5),
                    round(hi, 5),
                    flush=True,
                )
    write(name + "_diff", pairs)
    write(name + "_targets", price)
    write(name + "_hull", ceilings)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="main")
    p.add_argument("--iterations", type=int, default=3000)
    p.add_argument("modes", nargs="+", choices=["tune", "check", "test", "adv"])
    a = p.parse_args()
    for mode in a.modes:
        evaluation(Panel(mode, a.tag), a.iterations)
