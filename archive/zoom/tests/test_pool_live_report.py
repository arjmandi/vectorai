import numpy as np

from experiments.pool_live_report import feasible


def test_empty_point_and_end():
    q = np.array([[0.0, 2], [-1, 2], [-1, 2], [4, -1], [0.0, -1]])
    p = np.array([[-1.0, 2], [1, 1], [1, -3], [0, 0], [1, 2.0]])
    a, b, ok = feasible(q, p, np.ones(q.shape, bool))
    assert ok.tolist() == [False, True, False, False, True]
    assert np.array_equal(a[ok], [1.0, 0.5])
    assert np.array_equal(b[ok], [1.0, 1.0])


def test_possible_fractions():
    g = np.random.default_rng(42)
    q = g.normal(size=(1000, 7))
    p = g.normal(size=(1000, 7))
    z = g.random(q.shape) < 0.4
    z[:, 0] = True
    a, b, seen = feasible(q, p, z)
    for x in np.linspace(0.001, 1, 100):
        direct = ((q + p * x >= 0) | ~z).all(1)
        assert np.array_equal(direct, seen & (a <= x) & (x <= b))
    assert ((q[seen] + p[seen] * (a[seen, None] + b[seen, None]) / 2 >= -1e-14) | ~z[seen]).all()


def test_fresh_stops_still_require_the_exact_prefix_and_cost():
    import pytest

    from experiments.pool_live_report import verify_purchases
    from src.sparse_budget import INDEX

    plan = dict(initial=np.array([[[[0.0, 0.4, 0.1]]]]), bill=np.array([[[[5, 6, 8]]]]))
    paid = np.array([[[0, 1, 2]]])
    work = np.array([[[[0, 0], [6, 1], [8, 1]]]])
    rule = INDEX["next_1_8_6"]
    verify_purchases(plan, 0, rule, paid, work)
    for invalid in ([[[1, 2, 0]]], [[[0, 2, 1]]], [[[3, 1, 2]]]):
        with pytest.raises(ValueError):
            verify_purchases(plan, 0, rule, np.array(invalid), work)
    work[0, 0, 2, 0] -= 1
    with pytest.raises(ValueError):
        verify_purchases(plan, 0, rule, paid, work)
