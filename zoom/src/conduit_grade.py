"""Per-call increments and the two orders of changing reader and allocation."""

import numpy as np

from .beacon import require
from .capacity import VOTES
from .capacity_grade import adjust
from .conduit_policy import MAIN, OLD, PLANS, RANK, RETURN, ROUTES, TRIALS


def event_data(event, scheme):
    plan, vote, _ = TRIALS[scheme]
    route, budget = PLANS[plan]
    order = event["order"][ROUTES.index(route)]
    code = event["code"][VOTES.index(vote)]
    n = len(code)
    require(
        n > 0
        and order.shape == (8 * n,)
        and order.dtype.kind in "iu"
        and np.array_equal(np.sort(order), np.arange(8 * n))
        and code.shape == (n, 9)
        and code.dtype == np.uint8
        and code.max() < 16
        and not (code[:, 0] % 2).any()
        and (code[:, 1:] % 2).all(),
        "Missing event or invalid reply",
    )
    rank = np.empty_like(order)
    rank[order] = np.arange(8 * n)
    require((rank.reshape(n, 8)[:, 1:] > rank.reshape(n, 8)[:, :-1]).all(), "Infeasible order")
    return order, code, budget


def attribution(book, event, scheme, weights):
    order, codes, budget = event_data(event, scheme)
    require(book.n == len(codes), "Changed question count")
    _, idx = np.unique(book.article, return_inverse=True)
    i = np.arange(book.n)[:, None]
    word = np.diff(book.quality[i, codes].astype(float), axis=1)
    source = np.diff(book.truth[i, codes].astype(float), axis=1)
    increments = np.stack(
        (word, source, word * book.flags[:, 2, None], word * book.flags[:, 3, None]), axis=2
    )
    result = adjust(
        idx[order // 8], increments.reshape(-1, 4)[order], np.bincount(idx), weights, budget
    )
    require(not result[0].any(), "Original decision changed")
    return result


def substitution(values):
    """Both intermediate changes are realized with the corresponding queue reselection."""
    a, b, c, d = (np.asarray(values[k], float) for k in (OLD, RETURN, RANK, MAIN))
    require(
        a.shape == b.shape == c.shape == d.shape and np.isfinite(np.stack([a, b, c, d])).all(),
        "Unpaired changes",
    )
    first = b - a
    second = d - c
    before = c - a
    after = d - b
    quote = (first + second) / 2
    policy = (before + after) / 2
    interaction = second - first
    require(
        np.allclose(quote + policy, d - a, rtol=0, atol=1e-12)
        and np.allclose(interaction, after - before, rtol=0, atol=1e-12),
        "The effects do not reconstruct the total",
    )
    return dict(
        total=d - a,
        return_first=first,
        return_second=second,
        allocation_first=before,
        allocation_second=after,
        quotation=quote,
        allocation=policy,
        interaction=interaction,
    )


def substitutions(old, fresh, mask_old, mask_new, code_old, code_new):
    i = np.arange(old.n)
    stops = mask_old == 0
    now = mask_new == 0
    ref = old.quality[i, code_old]
    new = fresh.quality[i, code_new]
    same = fresh.quality[i, code_old]
    prior = old.quality[i, code_new]
    require(
        np.all((stops | (ref == same)) & (now | (new == prior)))
        and np.array_equal(code_old[stops & now], code_new[stops & now]),
        "Returned reader affected a purchased answer or an address",
    )
    groups = {
        "stop_both": stops & now,
        "new_read": stops & ~now,
        "new_stop": ~stops & now,
        "read_both": ~stops & ~now,
    }
    for key, sel in groups.items():
        yield dict(
            group=key,
            n=int(sel.sum()),
            different=int((sel & (mask_old != mask_new)).sum()),
            changed_code=int((sel & (code_old != code_new)).sum()),
            gains=int((sel & (new > ref)).sum()),
            losses=int((sel & (new < ref)).sum()),
            previous=ref[sel].sum(),
            returned=same[sel].sum(),
            ranked=prior[sel].sum(),
            current=new[sel].sum(),
        )
