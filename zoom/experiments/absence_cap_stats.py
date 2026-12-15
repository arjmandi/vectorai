"""Realized pointwise costs and paired, property-level uncertainty at a hard cap."""

import numpy as np

from src.data import RESULTS

from .absence_budget import STATIC, aggregate, alternatives, levels, memory, slab, summarize
from .absence_gate import HEADS
from .common import write

MARKS = ["reserve_500", "direct_500", "confidence_500", "share_500"]
COMPARE = ["upper", "direct_500", "confidence_500", "share_500", "many"]


def panel(fold, head):
    data, role, length, _ = memory(fold, head)
    choice = np.stack([data[k] for k in levels("many", head)], axis=1)
    cost = {k: length * w for k, w in zip(STATIC, [1, 1, 2, 2, 3, 3], strict=True)}
    with np.load(RESULTS / f"absence_{fold}_schedule_{head}.npz") as f:
        for name in f.files:
            idx = f[name]
            data[name] = choice[np.arange(len(idx)), idx - 1]
            cost[name] = length * idx
    order = list(data)
    scores = summarize([data[k] for k in order], [cost[k] for k in order], data["many"])
    frontier = slab(order, head, data, cost)
    rows = []
    for rule, score, extra in zip(order, scores, frontier, strict=True):
        rows.append(
            dict(
                fold=fold,
                head=head,
                method=rule,
                frac=score["cost"] / cost["many"].sum(),
                **score,
                **extra,
            )
        )
    keep = STATIC + MARKS
    matrix = np.stack([np.column_stack([data[k], cost[k]]) for k in keep], axis=1)
    return rows, {r: matrix[role == r].sum(0) for r in np.unique(role)}


def assess(table):
    y, c = table[..., :4], table[..., 4]
    idx = len(STATIC)
    ratio = 2 * y[..., 0] / np.maximum(1, y[..., 2] + y[..., 3])
    output = {key: ratio[..., j].mean(1) for j, key in enumerate(STATIC + MARKS)}
    for label, armed in (("upper", False), ("match", True)):
        f, *_ = alternatives(y, c, c[..., idx], STATIC, armed)
        output[label] = f.mean(1)
    output["work"] = c[..., idx].sum(1) / c[..., 5].sum(1)
    return output


def effects(panels, seed=537191, draws=5000):
    keys = sorted(set.union(*(set(d) for d in panels)))
    matrix = np.zeros((len(keys), len(panels), len(STATIC + MARKS), 5))
    for f, group in enumerate(panels):
        for label, row in group.items():
            matrix[keys.index(label), f] = row
    point = assess(matrix.sum(0)[None])
    rng = np.random.default_rng(seed)
    observed = []
    packed = matrix.reshape(len(keys), -1)
    for i in range(0, draws, 100):
        w = rng.multinomial(len(keys), np.ones(len(keys)) / len(keys), min(100, draws - i))
        b = (w @ packed).reshape(len(w), *matrix.shape[1:])
        if (b[:, :, 0, 4] <= 0).any():
            raise ArithmeticError("Empty fold")
        observed.append(assess(b))
    result = []
    alpha = 0.025 / len(COMPARE)
    for method in [*COMPARE, "match", "work"]:
        level = "work" if method == "work" else MARKS[0]

        def contrast(bundle, name=level, ref=method):
            return bundle[name] if ref == "work" else bundle[name] - bundle[ref]

        delta = np.concatenate([contrast(z) for z in observed])
        lo, hi, a, b = np.quantile(delta, [0.025, 0.975, alpha, 1 - alpha])
        result.append(
            dict(
                policy=MARKS[0],
                base=method,
                metric="work" if method == "work" else "f1",
                primary=int(method in COMPARE),
                seed=seed,
                draws=draws,
                groups=len(keys),
                value=point[level][0],
                reference=point[method][0] if method != "work" else 0.0,
                difference=contrast(point)[0],
                lo=lo,
                hi=hi,
                adjusted_lo=a,
                adjusted_hi=b,
            )
        )
    return result


def main():
    rows = []
    groups = []
    for head in HEADS:
        for fold in range(10):
            data, stats = panel(fold, head)
            rows.extend(data)
            if head == "flow":
                groups.append(stats)
    write("absence_cap_detail", rows)
    write("absence_cap", aggregate(rows))
    results = effects(groups)
    write("absence_cap_effects", results)
    for r in results:
        print(
            r["base"],
            *[round(100 * r[t], 3) for t in ("value", "difference", "adjusted_lo", "adjusted_hi")],
            flush=True,
        )


if __name__ == "__main__":
    main()
