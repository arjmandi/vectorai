from types import SimpleNamespace

import numpy as np
import pytest

from src.beacon import picks
from src.beacon_field import SIZE
from src.queue_budget import (
    AGAIN,
    ALL,
    DEPTH,
    FIXED,
    SCHEDULES,
    SEED,
    Purchases,
    assignment,
    decide,
    exhaustive,
    fees,
    mixture,
    one,
    order,
)
from src.trail import verify_trace
from tests.test_accord import fixture


@pytest.mark.parametrize("seed", range(5))
def test_physical_receipts(seed):
    base, raw, _, _ = fixture(seed)
    n = base.n
    st = Purchases(n, lambda i, j: raw[i, j])
    a = exhaustive(base.y["prior"], st)
    np.testing.assert_array_equal(a.code, 2 * picks(base.y, raw)[:, -1] + 1)
    st.audit(a.act)
    rows = verify_trace(st.trace, st.mask)
    np.testing.assert_array_equal(rows, np.tile(np.arange(8), (n, 1)))
    np.testing.assert_array_equal(st.total, raw[:, :, 6].sum(1))
    with pytest.raises(ValueError):
        st.buy(np.arange(n), np.zeros(n, int))
    t = Purchases(n, lambda i, j: raw[i, j])
    b = one(base.x.rich, t)
    np.testing.assert_array_equal(b.code // 2, base.x.rich.values["source"].argmax(1))
    t.audit(b.act)
    keys = np.arange(n) % 5
    u = Purchases(n, lambda i, j: raw[i, j])
    c = mixture(base, u, keys)
    u.audit(c.act)
    verify_trace(u.trace, u.mask)
    np.testing.assert_array_equal(SIZE[u.mask], DEPTH[keys])
    assert np.all((u.mask & (1 << (c.code // 2))) > 0)


@pytest.mark.parametrize("seed", range(6))
def test_queue_agreement(seed):
    a, raw, _, get = fixture(seed)
    n = len(raw)
    model = SimpleNamespace(
        predict=lambda x: dict(
            short=np.full(len(x), 0.31), gain=np.full(len(x), 0.14), harm=np.full(len(x), 0.05)
        )
    )

    def quote(i, j, full):
        assert full and len(i) == n
        x = np.zeros((n, 24), np.float32)
        x[:, [0, 12]] = 1
        return get()(i, j), x

    records = []
    for method in SCHEDULES:
        st = Purchases(n, lambda i, j: raw[i, j])
        delivered = decide(
            method,
            st,
            a.x.rich,
            a.x.weak,
            a.context,
            quote,
            dict(law=a.scores, forecast=model),
            SEED,
        )
        st.audit(delivered.physical)
        z = delivered.choice
        assert SIZE[z.act.mask].sum() == n
        assert (z.act.mask & st.mask == z.act.mask).all()
        records.append((z.code, z.act.trace))
    for other in records[1:]:
        np.testing.assert_array_equal(records[0], other)


def test_ties_and_errors():
    calls = []

    def receive(i, j):
        calls.append(len(i))
        return np.tile([0, 2, 1, 1, 1, 3, 200.0], (len(i), 1))

    st = Purchases(5, receive)
    for i, j in [
        ([1, 1], [0, 0]),
        ([0, 5], [0, 1]),
        ([0], [8]),
        ([1, 0], [1, 2]),
        ([0, 0], [-1, 0]),
    ]:
        with pytest.raises(ValueError):
            st.buy(np.array(i), np.array(j))
    assert not calls
    assert (exhaustive(np.ones((5, 8)), st).code == 1).all()
    assert calls == [40]
    assert fees([201] * 32 + [65]) == (2, 208 * 33)
    assert fees([201] * 32 + [211]) == (2, 208 * 32 + 216)
    for bad in (-1, 0, 1.1, 385, np.nan):
        st = Purchases(1, lambda i, j, bad=bad: np.array([[0, 1, 2, 1, 2, 1, bad]]))
        with pytest.raises(ValueError):
            st.buy(np.array([0]), np.array([3]))


def test_mix_and_timing():
    h = dict.fromkeys(FIXED, 0.2)
    a = assignment(2000, h, SEED)
    assert set(a) == set(range(5))
    np.testing.assert_array_equal(a[:150], assignment(150, h, SEED))
    with pytest.raises(ValueError):
        assignment(20, dict(reversed(h.items())), 0)
    with pytest.raises(ValueError):
        assignment(20, dict.fromkeys(FIXED, 0.21), 0)
    for panel in ("pilot", "part1", "part2", "part3"):
        v = order(panel)
        assert set(v[: len(ALL)]) == set(ALL) and len(v) == len(ALL) + len(AGAIN)
        assert v[len(ALL) :] == [x for x in v[: len(ALL)][::-1] if x in AGAIN]
