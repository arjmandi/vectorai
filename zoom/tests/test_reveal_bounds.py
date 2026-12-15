import numpy as np
import pytest

from src.reveal import Session
from src.reveal_bounds import contract, interval


def problem(seed, positive, degree=2):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 60)
    k = np.r_[0, np.sort(rng.uniform(0.01, 0.99, size=degree)), 1]
    u = rng.normal(size=(n, len(k)))
    g = rng.normal(size=(n - 1, len(k)))
    if seed % 3 == 0:
        u, g = u.round(), g.round()
    if positive:
        g = abs(g)
    return Session(k, u, g, rng.random(n - 1) < 0.25, rng.random(n - 1) < 0.25)


@pytest.mark.parametrize("seed", range(121))
def test_between_bounds(seed):
    s = problem(seed, True, seed % 5)
    y = s.solve()
    for divisions in (1, 3, 7):
        a, b = interval(s, divisions)
        s.verify(a)
        s.verify(b)
        assert np.all(y.release + 1e-8 >= a)
        assert np.all(y.release - 1e-8 <= b)
        x = contract(s, 0, divisions=divisions)
        achieved, upper = x.audit(s)
        assert abs(upper - y.utility) < 1e-8 and abs(achieved - y.utility) < 1e-8
        assert np.all(x.plan.release >= a) and np.all(x.plan.release <= b)


@pytest.mark.parametrize("seed", range(141))
def test_compressed_recovery(seed):
    s = problem(seed, seed % 2, seed % 6)
    y = s.solve()
    for error in (1e-12, 1e-6, 0.03, 0.5, 20.0):
        tol = error * len(s.site)
        z = contract(s, error, after=2, divisions=(seed % 2) * 3, center=seed % 4 < 2)
        actual, upper = z.audit(s)
        assert actual <= y.utility + 1e-8
        assert upper >= y.utility - 1e-8
        assert upper - actual <= z.loss_bound + 1e-8
        assert z.loss_bound <= tol + 1e-10


def test_bad_enclosure():
    s = Session([0, 1], [[1, 1], [1, 1]], [[0, -1]])
    with pytest.raises(ValueError):
        interval(s)
    with pytest.raises(ValueError):
        contract(s, -1)
    with pytest.raises(ValueError):
        contract(s, after=0)
    with pytest.raises(ValueError):
        contract(s, divisions=1)
    u = contract(s, 1e-8)
    assert u.audit(s)[0] == pytest.approx(s.solve().utility)
