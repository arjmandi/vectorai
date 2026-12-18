"""Allocate direct actions independently of all query contents and prompts."""

import numpy as np

from . import macadamia as m
from .guten import check

SEED = 173059
WEIGHTS = {
    "strict": (
        (m.HALF, m.SECOND, m.SPLIT),
        (0.27215788927961254, 0.4621945398638495, 0.265647570856538),
    ),
    "tolerance": (
        (m.BOX, m.HALF, m.PEAK),
        (0.3846431593716239, 0.4996986221366427, 0.11565821849173347),
    ),
    "equal": ((m.PRODUCT, m.ONE), (513 / 2048, 1535 / 2048)),
}
PROGRAMS = tuple(str(k) for k in m.FIXED) + tuple(WEIGHTS)
TRIALS = tuple(
    (name, mode)
    for name in PROGRAMS
    for mode in (("eager", "demand") if name in WEIGHTS or int(name) in m.COMPACT else ("plain",))
)


def program(name, n):
    check(name in PROGRAMS and n > 0)
    if name not in WEIGHTS:
        return np.full(n, int(name), int)
    keys, weight = WEIGHTS[name]
    check(abs(sum(weight) - 1) < 1.0e-12)
    shares = n * np.array(weight)
    count = np.floor(shares).astype(int)
    winners = np.argsort(-(shares - count), kind="stable")[: n - count.sum()]
    count[winners] += 1
    check(count.sum() == n and np.all(abs(count - shares) < 1.0))
    return np.random.default_rng(SEED).permutation(np.repeat(keys, count))


def placement(plan):
    check(plan.ndim == 1 and len(plan) and np.isin(plan, m.FIXED).all())
    return [(m.Spec.of(k), np.flatnonzero(plan == k)) for k in np.unique(plan)]


def dispatch(plan, boxes, rich, weak, locator):
    n = len(plan)
    p = np.full((n, 8), np.nan)
    ids = np.full((n, 2), -1, int)
    level = np.zeros(n, int)
    net = np.full(n, -1, int)
    for spec, i in placement(plan):
        v = m.magnitude(spec, boxes, rich, weak)[i]
        p[i] = v
        order = m.address(spec, v, locator[i])
        level[i] = spec.calls
        net[i] = spec.network
        if spec.calls:
            ids[i, 0] = order[:, 0]
        if spec.number == m.HALF:
            ids[i, 1] = order[:, 1]
    lead = p.argmax(1)
    needed = np.isin(plan, m.COMPACT)
    i = np.where(plan == m.PEAK)[0]
    needed[i] = m.compact_needed(m.PEAK, lead[i], ids[i, 0])
    check(np.array_equal(ids[:, 0] >= 0, level > 0) and np.array_equal(net >= 0, level > 0))
    check(np.array_equal(ids[:, 1] >= 0, plan == m.HALF))
    check(np.isfinite(p).all())
    return dict(p=p, lead=lead, request=ids, level=level, network=net, needed=needed)


def verify(plan, known, after, positions, visits, selected):
    n = len(plan)
    level = known["level"]
    asks = known["request"]
    check(np.array_equal(visits, level))
    check((after < 8).all() and (after >= -1).all())
    check(
        np.array_equal(asks[:, 0], after[:, 0])
        and np.array_equal(after >= 0, np.arange(2) < level[:, None])
    )
    same = plan != m.SECOND
    check(np.array_equal(asks[same, 1], after[same, 1]))
    two = level == 2
    check((after[two, 0] != after[two, 1]).all())
    check(selected.shape == (n,) and np.isin(selected, [0, 1, 2]).all())
    check(np.all(np.where(selected == 2, known["needed"], selected < level)))
    check((positions[:, 1] > positions[:, 0]).all() and (positions[:, 0] >= 0).all())
