from itertools import chain

import numpy as np
import pytest

from src.enumeration import Request
from src.enumeration_addresses import Surface
from src.graft import (
    RULES,
    bids,
    compare,
    costs,
    display,
    key,
    pair,
    plans,
    purchase,
    tilt,
    variables,
)
from src.revision_area import Menu
from src.revision_inputs import entry
from src.tally_choice import Decision


def point(a, b, y, t):
    def score(menu):
        g = menu.decision(t)
        return len(g & y) + int(not g and not y) - t * max(1, len(g))

    return score(b) - score(a)


@pytest.mark.parametrize("seed", range(16))
def test_switches(seed):
    rng = np.random.default_rng(seed)
    n = 3 + seed
    r = Request(
        ("Which", "one"),
        tuple(
            ("sky", "the", "fox", "dark", "rain", "hi", "there", "name", "FOX")[i % 9]
            for i in range(n)
        ),
    )
    raw = rng.normal(size=(n, 2)) * (seed % 4)
    if not seed:
        raw[:] = -50.0
    extended = rng.normal(size=(3, n, 2))
    if seed in (0, 1):
        extended[:] = -50.0
    h = rng.normal(size=(3, 4))
    a = entry(r, [raw])
    d = Decision(12, 4, 0.75, 1.5, 1.0, 0.0, 2.0, 0.45)
    b = pair(r, a, d, (extended, h))
    surf = Surface.from_request(r)
    assert a.menu.mapping.keys() <= b.menu.mapping.keys()
    assert tuple(surf.names(b.menu.addresses)) == b.menu.names
    assert b.examples.shape == (len(b.menu.names), 199)
    assert np.isfinite(variables([a], np.array([[12, 21]]))).all()
    named = display(b.menu)
    assert set(named["short"]) <= set(named["center"]) <= set(named["wide"])
    gold = frozenset(rng.choice(b.menu.names, len(b.menu.names) // 2).tolist())
    x, y = a.menu, b.menu
    s, c, g, z = compare(x, y, gold)
    assert s >= 0 and c >= 0 and z in (0, 1)
    points = sorted(set(np.clip(list(chain(x.release, y.release)) + [0.2, 0.5], 0.2, 0.5)))
    assert g == pytest.approx(
        sum(
            (r - left) * point(x, y, gold, (left + r) / 2)
            for left, r in zip(points[:-1], points[1:], strict=True)
        )
        / 0.30
    )
    p = np.asarray([x.mapping.get(k, 0) for k in y.names])
    for w in (0.0, 0.23, 0.99, 1.0):
        ref = Menu(y.names, y.addresses, w * p + (1 - w) * y.p, w * x.e + (1 - w) * y.e)
        assert y.value(ref) - x.value(ref) == pytest.approx((1 - w) * s - w * c)
    v = bids([a], np.array([[s, c, g, z]]), 0.5)
    assert tuple(v) == RULES and v["discount"][0] == pytest.approx(0.5 * (s - c))
    assert np.isfinite(np.stack(list(v.values()))).all()


def test_calibration():
    trial = np.array([[3.0, 2.0, 1.0, 1.0], [2.0, 5.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    assert tilt(trial) == (0.25, 0.25)
    trial[:, 2] = 7
    assert tilt(trial)[1] == 0
    trial[:, 2] = -10
    assert tilt(trial)[1] == 1
    assert tilt(np.zeros((1, 4))) == (0.0, 0.0)
    with pytest.raises(ValueError):
        tilt(trial[:, :3])


def test_queue():
    bill = np.array([[10, 100], [5, 30], [10, 100], [5, 30], [10, 100]])
    rank = np.array([0, 2, 1, 3, 4])
    bids = np.array([0.5, 0.3, 0.2, 0.3, -1.0])
    out = purchase(bill, rank, bids, 2, 600)
    assert list(out.selected) == [True, False, False, False, False]
    assert out.blocked == 3 and out.active == 4 and out.small == 40 and out.extra == 100
    out = purchase(bill, rank, bids, 4, 500)
    assert list(out.selected) == [False, True, False, True, False]
    out = purchase(bill, rank, bids, 4, 500, True)
    assert list(out.selected) == [True, False, False, False, False]
    assert out.slack == 40
    with pytest.raises(ValueError):
        purchase(bill, rank, bids, 3, 20)
    with pytest.raises(ValueError):
        purchase(bill, np.zeros(5), bids, 2, 600)
    assert len(set(map(key, plans()))) == 59


def test_work():
    for d in (384, 768):
        assert costs([16, 32], d) == 12 * (12 * 48 * d * d + 2 * (16 * 16 + 32 * 32) * d)
        with pytest.raises(ValueError):
            costs([513], d)
