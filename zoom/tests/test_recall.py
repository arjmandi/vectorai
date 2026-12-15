from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from src.absence import Request, flags
from src.absence_cap import extra
from src.absence_decision import Offer
from src.recall import Trace, ideal, propose, reached, tables, take, utility


def stage():
    q = [
        Request("Kal", "Blue and green", "What colors are on Kal?"),
        Request("Ya", "the", "Who was Ya?"),
    ]
    offers = [Offer((0, 4), ((0, 4), (9, 14)), (1.0,) * 12), Offer((0, 3), (), (2.0,) * 12)]
    arm = Trace.from_offers(SimpleNamespace(cut=0, many=True), offers, q, [10, 7])
    return q, offers, arm


def test_labels_and_targets():
    q, o, a = stage()
    b = a.push(a, o, o)
    c = b.push(a, o, o)
    y = [("Green", "blue"), ()]
    data = tables(y, c)
    assert data.shape == (2, 7, 4)
    for i, t in enumerate(q):
        for j in range(7):
            v = o[i].quote(t.sentence, j % 2 == 0) if j else ""
            assert tuple(data[i, j]) == flags(y[i], v)
    gain, risk = utility(data, np.array([4, 3]), 0.6)
    np.testing.assert_allclose(gain, [1.4, 0])
    np.testing.assert_equal(risk, [0, 0])
    assert c.x.shape[1] > b.x.shape[1] > a.x.shape[1]
    assert not c.has[1].any()
    assert a.has[0].all()


def test_bid_does_not_change_with_future_scores():
    _, o, a = stage()
    b = a.push(a, o, o)
    old = a.x.copy()
    p = propose(np.ones((2, 2)), a.has)
    b.x[:] *= 5
    np.testing.assert_array_equal(a.x, old)
    assert p.choice.tolist() == [1, 0]


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("allow", [True, False])
def test_preference_and_censoring(d, allow):
    p = np.ones((5, 2 * d))
    mask = np.full_like(p, allow, dtype=bool)
    bid = propose(p, mask)
    assert (bid.choice == (2 * d - 1 if allow else 0)).all()
    assert not bid.apply(1.0).any()
    assert (bid.apply(0.0) == bid.choice).all()
    mask[:, ::2] = False
    assert (propose(p, mask).choice == (2 * d if allow else 0)).all()
    assert not propose(-p, mask).apply(-1).any()
    p[0, 0] = np.nan
    with pytest.raises(ValueError):
        propose(p, mask)


@pytest.mark.parametrize("seed", range(240))
def test_exact_oracle(seed):
    rng = np.random.default_rng(seed)
    n = 4
    costs = rng.integers(1, 36, n)
    fraction = int(rng.integers(334, 1001))
    gold = rng.integers(2, size=n, dtype="B")
    v = np.zeros((n, 7, 4), int)
    v[:, 1:, 0] = (rng.random((n, 6)) < 0.27) * gold[:, None]
    for single in (True, False):
        best = -1
        for seq in product((1, 2, 3), repeat=n):
            d = np.asarray(seq)
            if (d - 1) @ costs > extra(costs, fraction):
                continue
            hits = [any(v[i, 1 : 2 * k + 1 : (2 if single else 1), 0]) for i, k in enumerate(d)]
            best = max(best, sum(hits))
        found, depth = ideal(v, costs, fraction, single=single)
        assert (depth - 1) @ costs <= extra(costs, fraction)
        assert found.sum() == best
        observed, _ = ideal(v, costs, fraction, depth, single=single)
        np.testing.assert_array_equal(observed, found)
        last, _ = ideal(v, costs, fraction, depth, newest=True, single=single)
        assert (last <= observed).all()


def test_bad_unseen_actions():
    v = np.zeros((1, 7, 4))
    with pytest.raises(ValueError):
        reached(np.array([[6, 0, 0]]), np.ones(1, int))
    with pytest.raises(ValueError):
        reached(np.array([[0, 0, 0]]), np.zeros(1, int))
    with pytest.raises(ValueError):
        take(v, np.array([-1]))
    with pytest.raises(ValueError):
        ideal(v, np.array([11]), 500, np.array([2]))
    with pytest.raises(ValueError):
        propose(np.array([[0.9, 0.8]]), np.ones((1, 2), bool), 5)
