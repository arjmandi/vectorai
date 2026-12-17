"""Paired uncertainty over names with within-draw reselection and three-scale checks."""

import numpy as np

from .guten import WIDTHS, check
from .hyacinth import BINARY, RECIPES, SINGLE

GENERATED = ("greedy", "who", "excluded", "vote")
METHODS = (*GENERATED, *RECIPES, "parser")
RIVALS = {
    "direct": ("greedy", *BINARY),
    "roles": ("who", "excluded", *SINGLE),
    "all_simple": (*GENERATED, *BINARY, *SINGLE),
    "forced": ("forced",),
    "greedy": ("greedy",),
    "parser": ("parser",),
}
SEED = 271289
DRAWS = 10000


def compare(counts):
    # Correct on both edits at each width, then all six answers on the same scenario.
    n = len(METHODS)
    check(counts.shape == (12, n, 4) and np.all((counts >= 0) & (counts <= 6)))
    check((counts[:, :, 3, None] <= counts[:, :, :3]).all() and (counts[:, -1] == 6).all())
    arr = np.concatenate(
        [counts[:, :, :3], counts[:, :, :3].mean(axis=2, keepdims=True), counts[:, :, 3:]], axis=2
    )
    draws = np.random.default_rng(SEED).multinomial(12, np.full(12, 1 / 12), DRAWS)
    sample = np.vstack([np.ones(12), draws]) @ arr.reshape(12, -1)
    sample = sample.reshape(DRAWS + 1, n, 5)
    result = []
    for name in ("joint", "symmetric", "joint_emphatic", "polar_difference", "vote"):
        own = sample[:, METHODS.index(name)]
        for tag, rivals in RIVALS.items():
            other = [r for r in rivals if r != name]
            pos = [METHODS.index(r) for r in other]
            best = sample[:, pos].max(axis=1)
            top = sample[0, pos].argmax(axis=0)
            # At the mean allow a distinct direct competitor at each width.
            best[:, 3] = best[:, :3].mean(1)
            delta = (own - best) * 100 / 72
            quant = np.quantile(delta[1:], (0.025, 0.975, 0.00625, 0.99375), axis=0)
            for i, k in enumerate((*map(str, WIDTHS), "average", "all_three")):
                mult = 3 if i == 3 else 1
                result.append(
                    dict(
                        subject=name,
                        against=tag,
                        methods=len(pos),
                        level=k,
                        top="varies" if i == 3 else other[top[i]],
                        n=72 * mult,
                        mine=round(own[0, i] * mult),
                        rival=round(best[0, i] * mult),
                        delta=delta[0, i],
                        lo=quant[0, i],
                        hi=quant[1, i],
                        sim_lo=quant[2, i] if i != 4 else "",
                        sim_hi=quant[3, i] if i != 4 else "",
                        positive=int((delta[1:, i] > 1e-10).sum()),
                        draws=DRAWS,
                        seed=SEED,
                    )
                )
    return result


def summarize(rows, original):
    out = []
    c = np.empty((12, len(METHODS), 4), dtype=int)
    check(len(rows) == 12 * len(METHODS) * 3)
    for i, k in enumerate(METHODS):
        for j, w in enumerate(WIDTHS):
            v = sorted(
                [r for r in rows if r["method"] == k and int(r["width"]) == w],
                key=lambda t: int(t["group"]),
            )
            check(list(map(lambda t: int(t["group"]), v)) == list(range(12)))
            c[:, i, j] = [int(t["both"]) for t in v]
            if j == 0:
                c[:, i, 3] = [int(t["all_three"]) for t in v]
            else:
                check(np.array_equal(c[:, i, 3], [int(t["all_three"]) for t in v]))
            stats = {
                field: sum(int(r[field]) for r in v)
                for field in (
                    "pairs",
                    "both",
                    "correct",
                    "same",
                    "one",
                    "reversed",
                    "yes",
                    "calls",
                    "inputs",
                    "labels",
                    "fallback",
                    "all_three",
                )
            }
            original_all = original["all", w]
            old = original["binary", w]
            check(stats["pairs"] == 72 and 2 * stats["both"] + stats["one"] == stats["correct"])
            if k == "greedy":
                check(
                    stats["both"] == old["both"]
                    and stats["correct"] == old["exact"]
                    and stats["same"] == old["same"]
                )
            total = original_all["both"] - old["both"] + stats["both"]
            correct = original_all["exact"] - old["exact"] + stats["correct"]
            out.append(
                dict(
                    method=k,
                    width=w,
                    **stats,
                    accuracy=100 * stats["correct"] / 144,
                    success=100 * stats["both"] / 72,
                    overall=total,
                    original=original_all["both"],
                    overall_n=original_all["pairs"],
                    overall_correct=correct,
                )
            )
    return out, compare(c)
