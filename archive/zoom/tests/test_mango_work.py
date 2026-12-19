import itertools

import numpy as np

from src.mango_work import allocate, body


def test_integer_upper_bound_and_regret():
    rng = np.random.default_rng(746)
    for _ in range(12):
        n, k = 5, 4
        p = np.sort(rng.dirichlet(np.ones(k), n), 1)[:, ::-1]
        c = rng.random(n) * p[:, 0]
        used, tab = allocate(p, c, list(range(n * k + 1)))
        y = np.column_stack((c, p.cumsum(1)))
        best = np.zeros(n * k + 1)
        for t in itertools.product(range(k + 1), repeat=n):
            best[sum(t)] = max(best[sum(t)], y[np.arange(n), t].sum())
        for j, d in enumerate(used):
            assert d.sum() == j and np.isclose(y[np.arange(n), d].sum(), tab[j, 1])
            assert tab[j, 1] <= best[j] + 1e-10 <= tab[j, 0] + 2e-10
            assert tab[j, 2] < 1 and tab[j, 3] <= 1
            if tab[j, 3] == 0:
                assert np.isclose(tab[j, 1], best[j])


def test_ties_and_primary_bill():
    n = 8
    zero = np.zeros((n, 8))
    d = dict(
        ids=zero,
        prior=zero,
        locator=np.zeros((n, 8, 6)),
        scores=np.zeros((3, n, 8)),
        choices=np.zeros((3, n, 8, 10, 8)),
    )
    t = body(d)
    assert (t["order"] == np.arange(8)).all()
    assert (t["costs"][..., 3, :].sum(-1) == 4).all()
    assert (np.abs(t["ledger"][..., 2]) < 1e-9).all()
