"""Reselect the most demanding comparator at each resolution in every paired draw."""

import numpy as np

from .clover import SIZES
from .clover_choice import trials
from .clover_grade import rates, verify
from .guten import check
from .lilac_grade import DRAWS, METRICS, SEED


def weights(n, draws=DRAWS):
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(n, np.full(n, 1 / n), draws + 1).astype("f")
    w[0] = 1
    return w


def panel(x, n, w):
    # All arguments to these products are nonnegative integers. The upper bound
    # applies to every partial sum as well as the final result.
    check(len(x) == len(n) == w.shape[1] and np.max(n) * w.shape[1] < (1 << 24))
    num = w @ x.reshape(len(x), -1).astype("f")
    denominator = (w @ n.astype("f")).astype("d")
    check((denominator > 0).all())
    return (num.reshape(len(w), x.shape[1], x.shape[2]).astype("d") * 100) / denominator[
        :, None, None
    ]


def paired(policies, report, choice, draws=DRAWS):
    verify(report)
    work = trials(policies, choice)
    mean = rates(report)
    w = weights(len(report["count"]), draws)
    output = []
    for h, k in enumerate(METRICS):
        score = panel(report["values"][:, :, :, h], report["count"][:, h], w)
        check(np.allclose(score[0], mean[:, :, h]))
        n = int(report["count"][:, h].sum())
        for test in work:
            i = test.target
            rivals = test.rivals
            # A different control may win at each resolution within the same draw.
            best = np.take(score, rivals, axis=2).max(2)
            leader = np.take(score[0], rivals, axis=1).argmax(1)
            truth = score[:, :, i]
            left = np.c_[truth, truth[:, 1:].mean(axis=1)]
            right = np.c_[best, best[:, 1:].mean(axis=1)]
            difference = left - right
            q = np.quantile(difference[1:], (0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4), axis=0)
            for a, u in enumerate((*SIZES, "mean")):
                output.append(
                    dict(
                        model=policies[i].model,
                        method=policies[i].name,
                        comparison=test.label,
                        competitors=len(rivals),
                        metric=k,
                        width=u,
                        n=n,
                        leader=policies[rivals[int(leader[a])]].name if a < 4 else "per_width",
                        mine=left[0, a],
                        best=right[0, a],
                        delta=difference[0, a],
                        lo=q[0, a],
                        hi=q[1, a],
                        sim_lo=q[2, a] if a else "",
                        sim_hi=q[3, a] if a else "",
                        positive=int((difference[1:, a] > 0).sum()),
                        draws=draws,
                        seed=SEED,
                    )
                )
        del score
    return output
