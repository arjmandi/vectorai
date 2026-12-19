"""Independent costs, feasible menus and error families for the inspection study."""

from itertools import product

import numpy as np

from .scatter_policy import BLOCK, WIDTHS, prefix

COLS = ("complete", "fraction")
BASES = (
    "bins_64",
    "selected_64",
    "local_64",
    "local_update_64",
    "integral_64",
    "broken_64",
    "continuous_64",
    "previous_local_64",
    "fixed96",
)


def pairs():
    comparisons = [("update_64", key) for key in BASES]
    for k in ("bins", "continuous"):
        comparisons.extend([(f"{k}_512", "fixed96"), (f"{k}_512", f"{k}_64")])
    result = [(a, b, col) for (a, b), col in product(comparisons, COLS)]
    if len(set(result)) != 26:
        raise ArithmeticError("Wrong family size")
    return result


def purchases(scores, mask, price, depth, method):
    if mask.dtype != bool or mask.shape != scores.shape or price.shape != mask.shape:
        raise ValueError("Check decision record")
    base = prefix(scores, depth)
    start = prefix(scores, 8)
    if (start & ~mask).any() or (method == "prefix" and not np.array_equal(mask, base)):
        raise ValueError("Initial or prefix choices changed")
    tokens = (price * mask).sum(1)
    target = (price * base).sum(1)
    ix = np.arange(0, len(scores), BLOCK)
    if (np.add.reduceat(tokens, ix) > np.add.reduceat(target, ix)).any():
        raise ValueError("Group overspend")
    shared = (mask & base).sum(1)
    checks = mask.sum(1)
    return dict(
        tokens=tokens,
        allowance=target,
        checks=checks,
        shared=shared,
        outside=checks - shared,
        unchecked=depth - shared,
        unchanged=(shared == depth) & (checks == depth),
        extra=checks > depth,
        fewer=checks < depth,
    )


def envelope(prefixes, limit, metric):
    """Support on at most two points follows from two constraints on mixing weights."""
    expected = {f"{k}_{n}" for k, n in product(("continuous", "bins"), WIDTHS)}
    if (
        set(prefixes) != expected
        or not np.isfinite(limit)
        or limit < 0
        or not np.isfinite([(v["price"], v[metric]) for v in prefixes.values()]).all()
    ):
        raise ValueError("Incomplete prefix curve")
    options = []
    for a, v in prefixes.items():
        if v["price"] > limit:
            continue
        options.append((v[metric], v["price"], a, a, 0.0))
        for b, w in prefixes.items():
            if w["price"] <= limit or w["price"] <= v["price"]:
                continue
            t = (limit - v["price"]) / (w["price"] - v["price"])
            point = (1 - t) * v[metric] + t * w[metric]
            options.append((point, limit, a, b, t))
    if not options:
        raise ValueError("No matching prefix")
    best, cost, first, second, t = min(options, key=lambda x: (-x[0], x[1], x[2], x[3]))
    return dict(best=best, cost=cost, first=first, second=second, mix=t)


def cross(full, possible, pools):
    checks = []
    for name, x in full.items():
        if np.any(x & ~possible):
            raise ArithmeticError("Impossible claimed completion")
        for other in (
            "bins_64",
            "continuous_64",
            "update_64",
            "bins_512",
            "continuous_512",
            "previous_local_64",
        ):
            y = full[other]
            for pop in ("primary", "four"):
                use = pools[pop]
                both = use & x & y
                won = use & x & ~y
                lost = use & ~x & y
                missed = use & ~x & ~y & possible
                impossible = use & ~possible
                total = sum(t.sum() for t in (both, won, lost, missed, impossible))
                if total != use.sum():
                    raise ArithmeticError("Nonpartition")
                checks.append(
                    dict(
                        method=name,
                        other=other,
                        subset=pop,
                        n=int(use.sum()),
                        possible=int((possible & use).sum()),
                        both=int(both.sum()),
                        won=int(won.sum()),
                        lost=int(lost.sum()),
                        missed=int(missed.sum()),
                        impossible=int(impossible.sum()),
                    )
                )
    return checks
