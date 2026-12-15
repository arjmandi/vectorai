"""Independent random replays and exact residual probabilities for zero-tolerance contracts."""

from fractions import Fraction

import numpy as np

from .finite_audit import cumulative, tail


def residual(last, question, rule):
    """Question omissions at a zero-tolerance cutoff, including a pair audit.

    Each sampled required site must occur in the prefix if the rule is respected.
    Thus extras outside that prefix never fix a missing *required* site.
    """
    if rule.allowed != 0 or len(last) != rule.n or rule.misses >= len(question):
        raise ValueError("Check zero-tolerance rule")
    ranked = np.sort(last)
    n = rule.n
    count = n - np.searchsorted(ranked, question, side="left")
    missing = np.where(question > 0, 1.0 - cumulative(n, rule.audit, 0)[count], 0)
    lo = np.partition(question, len(question) - 1 - rule.misses)[-rule.misses - 1]
    bad = n - int(np.searchsorted(ranked, lo, "left"))
    failure = tail(n, rule.audit, bad, 0) if lo else Fraction(0)
    if failure > rule.bound:
        raise ArithmeticError("Unprotected rule")
    return missing, float(failure)


def simulate(last, question, rank, fee, rule, seed, count, pairs=False):
    """Simulate the complete bill in bounded space, without a draw x question matrix."""
    if rule.allowed or len(last) != rule.n or rank.shape != fee.shape or len(question) != len(rank):
        raise ValueError("Invalid shape or audit")
    n, m = rank.shape
    if pairs:
        j = rank > 0
        steps = rank[j, None]
        cost = fee[j, None]
    else:
        steps, cost = rank, fee
    if len(steps) != rule.n:
        raise ValueError("Wrong number of units")
    sorted_ = np.sort(question)
    rng = np.random.default_rng(seed)
    cuts = np.empty(count, "i")
    paid = np.zeros(count, "i8")
    bill = np.zeros(count, "i8")
    # Audit extras not already purchased under the common prefix.
    for i in range(0, count, 96):
        seg = slice(i, min(i + 96, count))
        ids = np.asarray(
            [rng.choice(rule.n, rule.audit, replace=False) for _ in range(i, seg.stop)]
        )
        cut = last[ids].max(1)
        extra = steps[ids] > cut[:, None, None]
        cuts[seg] = cut
        paid[seg] = extra.sum((1, 2))
        bill[seg] = (cost[ids] * extra).sum((1, 2))
    omit = n - np.searchsorted(sorted_, cuts, side="right")
    paid += np.bincount(rank.ravel()).cumsum()[cuts]
    bill += np.bincount(rank.ravel(), weights=fee.ravel()).cumsum().astype("i8")[cuts]
    if np.any((paid < n) | (paid > n * m)) or np.any(bill > fee.sum()):
        raise ArithmeticError("Audit overcharge")
    return dict(seed=seed, cuts=cuts, reads=paid, price=bill, omit=omit)


def summarize(draw, n, rule):
    o = draw["omit"]
    rec = dict(
        seed=draw["seed"],
        mc=len(o),
        breach=int((o > rule.misses).sum()),
        frequency=np.mean(o > rule.misses),
        random_rate=o.mean() / n,
    )
    for name, key in (("draw_calls", "reads"), ("draw_tokens", "price"), ("draw_risk", "omit")):
        x = draw[key] / n
        rec[name] = x.mean()
        rec[name + "_se"] = x.std(ddof=1) / np.sqrt(len(x))
        for suffix, p in (("_low", 0.025), ("_median", 0.5), ("_high", 0.975)):
            rec[name + suffix] = np.quantile(x, p)
    return rec
