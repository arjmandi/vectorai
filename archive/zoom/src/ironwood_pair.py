"""Price curves, independently reselected direct comparators and paired book thresholds."""

import numpy as np

from .acacia_decision import LAST
from .azalea_compare import SCALES, SEED, maxima, weights
from .dogwood import BASES
from .guten import WIDTHS, check
from .ironwood import INF, PRICES, SCOPES
from .sycamore_pair import distinct


def demand(z, ceiling, w):
    """Minimum integer tolerance to meet each draw's direct counts at all three widths."""
    check(z.shape == (w.shape[1], 30, 3) and np.all(z <= INF) and np.all(z >= 0))
    check(ceiling.shape == (len(w), 3))
    cost = []
    for j in range(3):
        hist = np.stack([np.bincount(r, minlength=INF + 1) for r in z[:, :, j]])
        cases = w @ np.cumsum(hist[:, :INF], axis=1)
        # 225 if no affordable price can reach the target, including all impossible questions.
        price = np.sum(cases < ceiling[:, j, None], axis=1)
        check(np.all((price == INF) == (cases[:, -1] < ceiling[:, j])))
        cost.append(price)
    return np.stack([*cost, np.max(cost, axis=0)], axis=1)


def totals(a, g):
    rows = []
    n = len(a["books"]) * 30
    for b, base in enumerate(BASES):
        for i, k in enumerate(SCOPES):
            for j, width in enumerate(WIDTHS):
                z = a["price"][:, :, b, i, j]
                floor = a["optimistic"][:, :, b, i, j]
                original = g["hit"][:, :, -len(BASES) + b, j].sum()
                prior = g["possible"][:, :, 2 * b, j].sum()
                check(original <= prior <= (z == 0).sum())
                for cut in PRICES:
                    rows.append(
                        dict(
                            anchor=base,
                            scope=k,
                            width=width,
                            n=n,
                            price=cut,
                            original=int(original),
                            protected_menu=int(prior),
                            all_words=int((z <= cut).sum()),
                            added=int((z <= cut).sum() - original),
                            unlimited=int((z < INF).sum()),
                            indivisible=int((z > floor).sum()),
                            states=int(a["states"][:, :, b, i, j].max()),
                        )
                    )
    return rows


def envelope(d, past, w):
    names = d["methods"].tolist()
    direct = list(range(42)) + [names.index(LAST + "__independent")]
    x = d["hit"][:, :, direct].sum(1)
    if past is not None:
        older, a = past
        keep = [i for i, k in enumerate(older) if not k.endswith(".unprotected")]
        x = np.concatenate([a[:, keep], x], axis=1)
    size = x.shape[1]
    return size, maxima(w, x[:, distinct(x)])[:, :3]


def table(a, g, d, past=None):
    check(np.array_equal(a["books"], d["books"]) and np.array_equal(a["books"], g["books"]))
    n = len(a["books"])
    w = weights(n)
    size, top = envelope(d, past, w)
    original = g["hit"][:, :, -len(BASES)].sum(1)
    menu = g["possible"][:, :, 0].sum(1)
    thresholds = []
    rows = []
    for i, k in enumerate(SCOPES):
        z = a["price"][:, :, 0, i]
        price = demand(z, top, w)
        for j, key in enumerate((*map(str, WIDTHS), "all")):
            xs = price[:, j]
            q = np.quantile(xs[1:], [0.025, 0.975], method="inverted_cdf")
            thresholds.append(
                dict(
                    scope=k,
                    level=key,
                    n=30 * n,
                    methods=size,
                    need=int(xs[0]),
                    lo=int(q[0]),
                    hi=int(q[1]),
                    impossible=int((xs[1:] == INF).sum()),
                    seed=SEED,
                    draws=len(xs) - 1,
                )
            )
        for cut in PRICES:
            count = w @ (z <= cut).sum(1)
            for tag, bound, methods in (
                ("protected_menu", w @ menu, 1),
                ("original", w @ original, 1),
                ("direct", top, size),
            ):
                diff = 100 * (count - bound) / (30 * n)
                diff = np.column_stack([diff, diff.mean(1)])
                ci = np.quantile(diff[1:], [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4], axis=0)
                for j, scale in enumerate(SCALES):
                    rows.append(
                        dict(
                            scope=k,
                            price=cut,
                            against=tag,
                            methods=methods,
                            level=scale,
                            n=30 * n * (3 if j == 3 else 1),
                            mine=int(count[0, j] if j < 3 else count[0].sum()),
                            rival=int(bound[0, j] if j < 3 else bound[0].sum()),
                            delta=float(diff[0, j]),
                            lo=float(ci[0, j]),
                            hi=float(ci[1, j]),
                            sim_lo=float(ci[2, j]),
                            sim_hi=float(ci[3, j]),
                            positive=int((diff[1:, j] > 0).sum()),
                            seed=SEED,
                            draws=len(w) - 1,
                        )
                    )
    return thresholds, rows
