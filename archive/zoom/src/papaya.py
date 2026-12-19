"""Variable-depth continuations and a lawful interruption at any paid prefix."""

from dataclasses import replace

import numpy as np

from .beacon_field import POWERS, SIZE
from .data import CACHE
from .guten import check
from .overtake import BONUS, Reader, strength
from .quince import NAMES
from .rescue import Mixed
from .sumac_data import table
from .tilt import weights
from .trail import verify_trace
from .tulip import digest
from .velocity_store import check_seals

HOME = CACHE / "papaya"
PROFILES = ((2, 8, 4), (2, 8, 2), (2, 8, 0), (2, 2, 4), (2, 2, 2), (2, 2, 0), (0, 0, 0))
ARMS = tuple((reader, *p) for reader in (0, 1) for p in PROFILES)


def path(stage):
    check(stage in ("pilot", "tune", "check"))
    return HOME / (stage + "-traces.npz")


def reopen(stage):
    check_seals("PAPAYA-" + stage.upper() + "-PATHS")
    rows = table("papaya_" + stage + "_paths")
    f = path(stage)
    check({r["sha"] for r in rows} == {digest(f)})
    with np.load(f) as z:
        a = dict(z)
    check(np.array_equal(a["arms"], ARMS))
    return a


def model(state, source, law):
    from . import gather_model, nearby, rescue_model

    y = state.prior
    b = state.work.bank
    words = nearby.Streams(b.word, b.qp, b.token, b.dp, state.ids).verify(y, state.span)
    rich = gather_model.Models("field").observe(
        y, words, state.features, nearby.design(y, state.bag)
    )
    weak = rescue_model.Models("field").observe(y, state.bag, state.features)
    x = Mixed(rich, weak, 0.75, 1.0)
    check(np.array_equal(x.values["source"], source[NAMES.index("blend_75")]))
    return Reader(x, law)


def canonical(reader, rule, raw):
    return reader.replay(raw, rule)


def price(rule, terms):
    u, v, z = terms
    check((u, v, z) in PROFILES)
    return replace(rule, start=0, u=u, v=v, tilt=z)


def prefixes(prior, locator, terms, trace, mask, raw, cost):
    h = verify_trace(trace, mask)
    n = len(mask)
    check(np.all(h[:, 0] >= 0) and prior.shape == h.shape and cost.shape == (n, 8, 2))
    u, v, z = terms
    bonus = BONUS[z] * np.log(weights(locator, u, v))
    scores = prior.astype("d") + 1.5 * strength(raw) + bonus
    wins = np.zeros(h.shape, "u1")
    out = np.zeros(cost.shape, "i")
    billed = np.zeros((n, 2), "i")
    keep = np.full(h.shape, -np.inf)
    for k, j in enumerate(h.T):
        i = np.flatnonzero(j >= 0)
        q = j[i]
        keep[i, q] = scores[i, q]
        billed[i] += cost[i, q].astype("i")
        wins[:, k] = keep.argmax(1)
        out[:, k] = billed
        check(np.all(keep[np.arange(n), wins[:, k]] > -np.inf))
    full = np.where((mask[:, None] & POWERS) != 0, scores, -np.inf)
    check(np.array_equal(full.argmax(1), wins[:, -1]) and (out[:, 0] > 0).all())
    check(np.array_equal(out[:, -1], (cost * ((mask[:, None] & POWERS) != 0)[:, :, None]).sum(1)))
    return wins, out


def complete(reader, rule, raw, cost):
    traces = []
    for r, u, v, t in ARMS:
        policy = price(rule, (u, v, t))
        ans = canonical(reader, policy, raw[r])
        a = ans.act
        wins, bill = prefixes(
            reader.prior, reader.locator, (u, v, t), a.trace, a.mask, raw[r], cost[r]
        )
        check(np.array_equal(ans.code, 2 * wins[:, -1] + 1))
        untouched = (a.mask[:, None] & POWERS) == 0
        copy = raw[r].copy()
        copy[untouched, 2:6] = 91.0
        alt = canonical(reader, policy, copy)
        check(np.array_equal(alt.code, ans.code) and np.array_equal(alt.act.trace, a.trace))
        traces.append((a.trace, a.mask, wins, bill))
    trace, mask, win, bill = map(np.stack, zip(*traces, strict=True))
    return dict(
        arms=np.asarray(ARMS),
        trace=trace,
        mask=mask,
        win=win,
        bill=bill,
        depth=SIZE[mask].astype("u1"),
    )


def allocate(order, depth, budgets):
    """For the next job, the available balance uses only previously completed reads."""
    n = len(order)
    check(order.shape == depth.shape == (n,) and np.all(np.sort(order) == np.arange(n)))
    check(
        depth.min() >= 1 and depth.max() <= 8 and (budgets >= 0).all() and (budgets <= 8 * n).all()
    )
    start = np.r_[0, np.cumsum(depth[order], dtype="i")[:-1]]
    out = np.empty((len(budgets), n), "u1")
    out[:, order] = np.minimum(depth[order], np.maximum(0, budgets[:, None] - start))
    check(np.array_equal(out.sum(1), np.minimum(budgets, depth.sum())))
    check(np.all(((out > 0) & (out < depth)).sum(1) <= 1))
    return out


def verify(order, depth, budget, spend):
    left = budget
    for i in order:
        used = 0
        while left > 0:
            used += 1
            left -= 1
            if used == depth[i]:
                break
        check(spend[i] == used)
    check(left == max(0, budget - int(depth.sum())))
