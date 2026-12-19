"""Reallocate actual and opening-shuffled policies. Integrate over all final permutations."""

import numpy as np

from .guava_stats import paired, prior_queue, run_queue
from .guten import check
from .lychee import LIMITS, bids
from .lychee_grade import choose, constants, details, selection
from .mango_grade import FIELDS, QUALITY, denominators
from .mango_stats import SEED
from .papaya_order import SEED as ORDER_SEED
from .papaya_stats import selection as old_choices


def scores(stage, x, anchor, prices):
    limit = x["limit"]
    n, late, hard = map(int, limit.sum(0))
    denom = denominators(limit)
    ref = anchor.sum(0)[:4] / denom[:4]
    choices = selection(x)
    check(all(choices[k] == v for k, v in constants().items()))
    if stage == "tune":
        check(choices == choose(limit, x["totals"], ref))
    mean = x["values"].sum(2) / denom
    check((mean[:, :, 6] == mean[:, :1, 6]).all() and (mean[:, :, :6] <= 1 + 1e-10).all())
    records = []
    for (role, (i, b)), vals in zip(choices.items(), mean, strict=True):
        check(b in LIMITS)
        for label, y in zip(("reader", "shuffle", "assigned"), vals, strict=True):
            gap = max(0.0, max(ref - y[:4]))
            check(y[6] * n == n * b // 64)
            records.append(
                dict(
                    stage=stage,
                    role=role,
                    allocation=label,
                    units=b,
                    **details(i),
                    n=n,
                    late_n=late,
                    hard_n=hard,
                    **dict(zip(FIELDS, y, strict=True)),
                    deficit=gap,
                    strict=int(gap <= 1e-12),
                    tolerance=int(gap <= 0.01 + 1e-12),
                    strict_ratio=prices[0.0] / y[6],
                    tol_ratio=prices[0.01] / y[6],
                )
            )
    return records


def extra(prototype, label, a, b, counts):
    out = []
    for k, key in enumerate(QUALITY):
        denom = np.where(counts[:, k] > 0, counts[:, k], np.nan)
        delta = 100 * (a[:, k] - b[:, k]) / denom
        valid = delta[1:][np.isfinite(delta[1:])]
        lo, hi = np.quantile(valid, [0.025, 0.975])
        out.append(
            dict(
                prototype,
                against=label,
                metric=key,
                n=int(denom[0]),
                mine=100 * a[0, k] / denom[0],
                rival=100 * b[0, k] / denom[0],
                delta=delta[0],
                lo=lo,
                hi=hi,
                defined=int(len(valid)),
                seed=SEED,
            )
        )
    return out


def uniform_mean(histogram, by_article, w, n):
    """Expected total if drawn requests receive a uniform permutation of the paid depths."""
    check(np.array_equal(histogram.sum(1), n) and (histogram >= 0).all())
    d = histogram.shape[1]
    check(by_article.shape[:2] == (w.shape[1], d))
    z = w @ by_article.reshape(len(by_article), -1)
    return np.einsum("ij,ijk->ik", histogram / n[:, None], z.reshape(len(w), d, -1))


def reallocate(study, i, b, w, counts, old):
    n = len(study.book.cluster)
    v, initial, later, s, r = study.setup(i)
    perm = np.random.default_rng(ORDER_SEED).permutation(n)
    budgets = counts[:, 0].astype(int) * b // 64
    hist = np.broadcast_to(np.eye(9), (n, 9, 9))
    values = np.concatenate((v, hist), axis=-1)
    pair = []
    for j, key in enumerate((initial, initial[perm])):
        y, d = bids(key, later, s, r)
        real, val, bill, change = run_queue(y, d, study.book.cluster, w, budgets, values)
        check(np.array_equal(bill, budgets))
        check(np.allclose(val[0, : len(FIELDS)], old[j].sum(0), rtol=0, atol=1e-8))
        check(np.array_equal(val[:, len(FIELDS) :] @ np.arange(9), bill))
        pair.append((val[:, : len(FIELDS)], bill))
        if j == 0:
            check(np.allclose(v[np.arange(n), real[perm]].sum(0), old[2].sum(0), rtol=0, atol=1e-8))
            by_article = np.zeros((w.shape[1], 9, 4))
            np.add.at(by_article, study.book.cluster, v[:, :, :4])
            h = val[:, len(FIELDS) :]
            expected = uniform_mean(h, by_article, w, counts[:, 0])
            distribution = h[0]
            movement = 100 * (change[1:] / counts[1:, 0]).mean()
    return pair, expected, distribution, movement


def intervals(stage, study, x, earlier, w, counts, panel, anchor):
    position = old_choices(earlier)
    h = list(position).index("cap_2")
    old, _ = prior_queue(study.book, position["cap_2"], w, counts, earlier["values"][h])
    out = []
    allocations = []
    primary = None
    for (role, (i, b)), vals in zip(selection(x).items(), x["values"], strict=True):
        pair, expected, d, change = reallocate(study, i, b, w, counts, vals)
        body = paired(stage, role, i, w, counts, panel, anchor, *pair)
        a, bill = pair[0]
        body += extra(body[0], "uniform", a, expected, counts)
        if b == 48:
            check(np.array_equal(old[0][1], bill))
            body += extra(body[0], "earlier_cap", a, old[0][0], counts)
            if role == "main_48":
                primary = a
            else:
                check(primary is not None)
                body += extra(body[0], "main_48", a, primary, counts)
        out += body
        allocations.append(
            dict(
                stage=stage,
                role=role,
                index=i,
                units=b,
                mean_changed_pct=change,
                **{"depth_" + str(k): int(t) for k, t in enumerate(d)},
                calls=int(bill[0]),
                opening=int(sum(d[1:])),
                repeat=int(bill[0] - sum(d[1:])),
                smallest=int(bill[1:].min()),
                largest=int(bill[1:].max()),
            )
        )
    return out, allocations
