"""Minimum review costs for exact memberships in a sequence of nested displays."""

from dataclasses import dataclass

import numpy as np

from .native import extension


def _cost(x):
    a = np.asarray(x)
    if a.dtype.kind not in "iu" or not a.size or a.min() < 1 or a.max() > 10**8:
        raise ValueError("Positive bounded integer costs required")
    return a.astype("i", copy=False)


@dataclass
class Proof:
    show: np.ndarray
    paid: np.ndarray
    greedy: np.ndarray
    mandatory: np.ndarray
    involved: np.ndarray
    tokens: np.ndarray
    nodes: np.ndarray
    open: np.ndarray
    rules: np.ndarray


def certificate(cost, fee, lower, upper, forecast, caps, nested=True, exact=True, limit=1000000):
    """Prove the hypothesized display using the smallest set of forecast replies.

    With actual outcomes as forecast this is the auditor's retrospective optimum.
    With a guess as forecast it is only a request plan until the replies are seen.
    """
    if type(limit) is not int or limit < 1 or type(nested) is not bool or type(exact) is not bool:
        raise ValueError("Check search configuration")
    shape, mask, stats = extension("admission").run(
        _cost(cost),
        _cost(fee),
        np.asarray(lower, "d"),
        np.asarray(upper, "d"),
        np.asarray(forecast, "d"),
        _cost(caps),
        nested,
        exact,
        limit,
    )
    if exact and stats[:, 2].any() and limit == 1000000:
        raise RuntimeError("The search cap left an unclosed minimum")
    return Proof(shape, *mask.transpose(1, 0, 2), *stats.T)


def quotas(cost, stages, show, nested=True):
    """Check all levels, regardless of which ones have language references."""
    a = _cost(cost)
    c = _cost(stages)
    b = np.asarray(show)
    if (
        a.ndim != 2
        or c.ndim != 1
        or not np.all(np.diff(c) > 0)
        or b.shape != (len(a), len(c), a.shape[1])
        or b.dtype != bool
    ):
        raise ValueError("Check output format")
    spend = (a[:, None, :] * b).sum(2)
    if np.any(spend > c) or (nested and (b[:, :-1] & ~b[:, 1:]).any()):
        raise ArithmeticError("Over budget or lost an earlier address")
    return spend


@dataclass
class Decisions:
    show: np.ndarray
    paid: np.ndarray
    rounds: np.ndarray
    work: np.ndarray
    messages: np.ndarray


def run(cost, fee, lower, upper, forecast, caps, observe, policy="minimum", batch=0, nested=True):
    """Sparse adaptive read. The callback sees only newly paid (query, address) IDs."""
    if policy not in ("minimum", "greedy", "width", "priority", "upper", "lower", "unit", "all"):
        raise ValueError(policy)
    if type(batch) is not int or batch < 0:
        raise ValueError("Invalid batch")
    cost = _cost(cost)
    fee = _cost(fee)
    n, m = fee.shape
    lo, hi, x = [np.asarray(z, "d").copy() for z in (lower, upper, forecast)]
    if (
        not (lo.shape == hi.shape == x.shape == cost.shape)
        or cost.ndim != 2
        or n != len(x)
        or m > cost.shape[1]
    ):
        raise ValueError("Invalid shape")
    if policy == "upper":
        x[:] = hi
    if policy == "lower":
        x[:] = lo
    if not np.all((lo <= x) & (x <= hi)):
        raise ValueError("Outside forecast bounds")
    paid = np.zeros((n, m), bool)
    rounds = np.zeros(n, "i")
    work = np.zeros(n, "i")
    show = np.zeros((n, len(caps), cost.shape[1]), bool)
    active = np.arange(n)
    charges = np.ones_like(fee) if policy == "unit" else fee
    logs = []
    for _ in range(m + 1):
        if not len(active):
            break
        decision = certificate(
            cost[active],
            charges[active],
            lo[active],
            hi[active],
            x[active],
            caps,
            nested,
            exact=policy in ("minimum", "unit"),
        )
        show[active] = decision.show
        work[active] += decision.nodes.astype("i")
        if policy == "all":
            buy = ~paid[active]
        elif policy in ("width", "priority"):
            live = decision.involved
            if policy == "width":
                key = hi[active, :m] - lo[active, :m]
            else:
                key = hi[active, :m]
            chosen = np.where(live, key, -np.inf).argmax(1)
            buy = live & (np.arange(m)[None, :] == chosen[:, None])
        else:
            buy = decision.paid.copy()
        if batch and batch < m:
            value = hi[active, :m] - lo[active, :m]
            ranks = np.where(buy, (1.0 + decision.mandatory) * value / fee[active], -1.0)
            keep = np.argsort(np.argsort(-ranks, axis=1, kind="stable"), axis=1, kind="stable")
            buy &= keep < batch
        if not buy.any():
            break
        query, col = np.nonzero(buy)
        posit = active[query]
        if paid[posit, col].any():
            raise ArithmeticError("Bought a position twice")
        answers = np.asarray(observe(posit, col), "d")
        if (
            answers.shape != col.shape
            or not np.isfinite(answers).all()
            or not ((lo[posit, col] <= answers) & (answers <= hi[posit, col])).all()
        ):
            raise ValueError("Invalid reply")
        x[posit, col] = lo[posit, col] = hi[posit, col] = answers
        paid[posit, col] = True
        active = active[buy.any(1)]
        rounds[active] += 1
        logs.append([len(active), len(col), int(fee[posit, col].sum())])
    else:
        raise ArithmeticError("Did not terminate")
    quotas(cost, caps, show, nested)
    return Decisions(show, paid, rounds, work, np.asarray(logs, int).reshape(-1, 3))
