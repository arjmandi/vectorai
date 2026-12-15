from itertools import product

import numpy as np
import pytest

from src.claim_field import certify, euler, ordered
from src.claim_mask import Requirements


@pytest.mark.parametrize("seed", range(77))
def test_mesh_law_and_coupling(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(2, 10))
    p = g.uniform(0, 0.82, n)
    q = g.uniform(p, 1.0, n)
    q[0] = p[0]
    c = g.integers(1, 8, n)
    law = Requirements(p, q, c)
    mask = np.array(list(product([False, True], repeat=n)))
    exact = np.exp(law.evidence(mask))
    caps = [0, 3, 7, 9, 22]
    optimum = np.exp(law.best(caps).log_mass)
    steps = int(g.integers(1, 37))
    v, eps, _ = euler(law, steps)
    lo, hi = ordered(law, v)
    d = q - p
    for i in range(1, n):
        for y, forecast in [(0.0, v.p[i]), (1.0, v.q[i])]:
            rate = -np.log(d[i])
            a = p[i] / (1 - d[i])
            for _ in range(steps):
                y += min(1.0, rate / steps) * (a - y)
            assert forecast == pytest.approx(y, abs=1e-14)
    approx = np.exp(v.evidence(mask))
    assert np.max(abs(exact - approx)) <= eps + 1e-14
    assert np.all(np.exp(lo.evidence(mask)) <= np.minimum(exact, approx) + 1e-14)
    assert np.all(np.exp(hi.evidence(mask)) >= np.maximum(exact, approx) - 1e-14)
    report = certify(law, steps, caps)
    gained = np.exp(law.evidence(report.decisions))
    assert np.all(optimum - gained <= report.regret + 1e-14)
    assert np.all(report.high >= optimum - 1e-14)
    assert np.all(report.low <= gained + 1e-14)


def test_absent_bonds():
    x = Requirements([0.0, 0.99, 0.8], [0.0, 0.99, 0.8], [1, 1, 1])
    y, b, reset = euler(x, 1)
    assert reset == 0 and b == 0 and np.array_equal(x.p, y.p)
    with pytest.raises(ValueError):
        euler(x, 0)
    with pytest.raises(ValueError):
        ordered(x, Requirements([0.1], [0.3], [1]))
    with pytest.raises(ValueError):
        Requirements([0.1], [0.3], [2147483647]).prices()
