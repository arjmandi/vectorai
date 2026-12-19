"""Replicated-queue inference. Rebuild allocations and reselect all fixed controls."""

import numpy as np

from .guava import Bursts, consecutive, verify
from .guten import check
from .mango_grade import QUALITY
from .mango_stats import SEED, envelope
from .papaya import allocate
from .papaya_grade import RULES, decode
from .papaya_order import SEED as ORDER_SEED


def paired(stage, role, index, w, counts, panel, anchor, actual, shuffled):
    q, calls = actual
    b, other = shuffled
    check(np.array_equal(calls, other))
    div = np.where(counts > 0, counts, np.nan)
    work = calls / counts[:, 0]
    flat, exact, mix = envelope(panel, work)
    values = [("fixed", 0, flat), ("exact_mixture", 0, exact), ("mixture", 0, mix)]
    for name, z in (("shuffle", b), ("eight", w @ anchor[:, :4])):
        values.extend((name, k, z[:, k] / div[:, k]) for k in range(4))
    out = []
    for label, k, u in values:
        mine = q[:, k] / div[:, k]
        diff = 100 * (mine - u)
        valid = diff[1:][np.isfinite(diff[1:])]
        lo, hi = np.quantile(valid, [0.025, 0.975])
        out.append(
            dict(
                stage=stage,
                role=role,
                index=int(index),
                against=label,
                metric=QUALITY[k],
                n=int(counts[0, k]),
                articles=w.shape[1],
                bill=work[0],
                mine=100 * mine[0],
                rival=100 * u[0],
                delta=diff[0],
                lo=lo,
                hi=hi,
                draws=len(w) - 1,
                defined=len(valid),
                seed=SEED,
            )
        )
    return out


def run_queue(bids, depth, cluster, weights, budgets, values, draws=(0, 488, 7055)):
    """Attach the indicator for a different outcome depth than the original allocation."""
    tab = Bursts.make(bids, depth)
    n, stages, m = values.shape
    actual = tab.tally(n, budgets[0])
    mismatch = np.arange(stages)[None, :] != actual[:, None]
    tagged = np.concatenate([values, mismatch[..., None]], axis=2)
    result, calls = tab.apply(cluster, weights, budgets, tagged)
    verify(bids, depth, tab, cluster, weights, budgets, tagged, result, draws)
    check(result[0, m] == 0 and np.array_equal(result[:, 6], calls))
    return actual, result[:, :m], calls, result[:, m]


def prior_queue(book, idx, w, counts, old):
    j, h, cap, b = decode(idx)
    depth = np.minimum(book.depth[h], cap)
    order = book.priority[j]
    n = len(order)
    perm = np.random.default_rng(ORDER_SEED).permutation(n)
    budgets = counts[:, 0].astype(int) * b // 8
    values = np.concatenate([book.fallback[j // len(RULES), :, None], book.pay[h]], axis=1)
    pairs = []
    records = []
    for i, route in enumerate((order, order[perm])):
        bids = consecutive(route, depth)
        real, val, bill, change = run_queue(bids, depth, book.cluster, w, budgets, values)
        check(np.array_equal(real, allocate(route, depth, budgets[:1])[0]))
        x = book.aggregate(book.trial(j, h, real))
        check(np.allclose(x, old[i], rtol=0, atol=1e-8))
        check(np.allclose(val[0], old[i].sum(0), rtol=0, atol=1e-8))
        pairs.append((val, bill))
        fixed = w @ old[i, :, 6]
        change_rate = 100 * change[1:] / counts[1:, 0]
        records.append(
            dict(
                allocation=("reader", "shuffle")[i],
                n=n,
                draws=len(w) - 1,
                calls=bill[0],
                min_calls=bill[1:].min(),
                max_calls=bill[1:].max(),
                saturated=(bill[1:] < budgets[1:]).sum(),
                changed_budget=(bill[1:] != fixed[1:]).sum(),
                mean_abs_calls=np.abs(bill[1:] - fixed[1:]).mean(),
                mean_changed_pct=change_rate.mean(),
                max_changed_pct=change_rate.max(),
                mean_abs_f1=(
                    100 * np.abs(val[1:, 0] - w[1:] @ old[i, :, 0]) / counts[1:, 0]
                ).mean(),
            )
        )
    return pairs, records
