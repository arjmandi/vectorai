from math import comb

import numpy as np
import pytest

from experiments.pupil_audit import LIMITS, audit
from src.census import solve
from src.membership import vocabulary
from src.pupil_law import MODES, Law


@pytest.mark.parametrize("seed", range(19))
def test_laws(seed):
    rng = np.random.default_rng(seed)
    n = 3 + seed
    value = rng.normal(size=(n, 2))
    text = ("Jan", "the", "JAN", "and", ",", "John", "Doe", "were", "there") * (n // 9 + 1)
    token = vocabulary(text[:n])
    a, b = Law.from_scores(value), Law.from_scores(value + [5, -5])
    assert np.allclose(a.divergence(b), 0.0, atol=1.0e-10)
    assert np.allclose(a.means, b.means)
    view = solve(value, token, 0.20)
    assert np.allclose(a.z, view.logz)
    h = rng.normal(size=4)
    assert np.allclose(a.prior(h), view.mixture(h, 0.75, 1.5, 2.0))
    other = Law.from_scores(value + np.array([0.8, 0]))
    assert np.all(a.divergence(other)[:3] < 1.0e-8)
    if n >= 4:
        assert a.divergence(other)[3] > 0


@pytest.mark.parametrize("n", (1, 2, 3, 7, 10, 26, 64))
def test_empty_and_ties(n):
    moment = Law.from_scores(np.zeros((n, 2)))
    expected = [comb(n + k, 2 * k) for k in range(n + 1)]
    for j in range(min(n + 1, 4)):
        cnt = expected[j] if j < 3 else sum(expected[3:])
        assert moment.z[j] == pytest.approx(np.log(float(cnt)))
        assert moment.entropy[j] == pytest.approx(moment.z[j])
    assert (moment.means[:, n + 1 :] == 0).all()
    assert np.allclose(moment.means[:, 0], 0)


def test_checks():
    for value in (np.zeros(1), np.zeros((2, 3)), np.zeros((0, 2)), np.full((4, 2), np.nan)):
        with pytest.raises(ValueError):
            Law.from_scores(value)
    with pytest.raises(ValueError):
        Law.from_scores(np.zeros((2, 2))).divergence(Law.from_scores(np.zeros((3, 2))))


@pytest.mark.parametrize("kind", MODES)
def test_all_objectives(kind):
    mx = pytest.importorskip("mlx.core")
    prior = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        for seed in range(40):
            for name, v in audit(seed, kind).items():
                assert v <= LIMITS[name]
    finally:
        mx.set_default_device(prior)
