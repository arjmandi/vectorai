from itertools import product

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import binom

from src.duet import Rule, complete
from src.ticket import Screen, calibrate, mistake_scores, proposal, screen, signals


@pytest.mark.parametrize("scale", [0.0, 0.12, 0.25, 0.31, 0.50, 0.875])
@pytest.mark.parametrize("n", [2, 3, 7, 9, 10, 19, 65, 136])
def test_permutation_bound_with_ties(scale, n):
    rng = np.random.default_rng(n)
    # Force different exits to turn on in different orders, also exact ties and infinite scores.
    v = rng.integers(10, size=(n + 1, 4)) / 10
    v[v > 0.8] = np.inf
    w = rng.random(v.shape) < 0.35
    s = mistake_scores(v, w)
    selected = 0
    union = 0
    for j in range(n + 1):
        cap = calibrate(np.delete(s, j), scale)
        fire = np.flatnonzero(v[j] < cap.threshold)
        if fire.size:
            selected += int(w[j, fire[0]])
        union += int(s[j] < cap.threshold)
    assert selected <= union <= int(scale * (n + 1))


@pytest.mark.parametrize(
    "alpha,delta,n", list(product([0.1, 0.5, 0.75, 0.001], [0.005, 0.05, 0.5, 0.99], [5, 10, 512]))
)
def test_largest_binomial_limit(alpha, delta, n):
    v = calibrate(np.arange(n), alpha, delta)
    h = max(k for k in range(int(alpha * (n + 1)) + 1) if binom.cdf(k - 1, n, alpha) <= delta)
    assert h == v.index
    assert v.tail <= delta
    assert v.marginal <= alpha
    assert v.threshold == (h - 1 if h else -np.inf)


def test_ties_first_threshold_bad_inputs():
    assert calibrate([0.1, 0.1, np.inf], 0.5).threshold == 0.1
    assert calibrate([np.inf], 0.5).threshold == np.inf
    assert calibrate([1.0, 2.0], 0).threshold == -np.inf
    # Lowering the threshold can expose an incorrect second exit when a correct first exit disappears.
    s = mistake_scores([[0.8, 0.4]], [[False, True]])
    assert s[0] == 0.4
    for a, b in [([[1]], [1]), ([1], [True]), ([[1]], [[0]]), ([[np.nan]], [[True]])]:
        with pytest.raises(ValueError):
            mistake_scores(a, b)
    for v, a, d in [([1], 2, None), ([np.nan], 0.5, None), ([], 0.5, None), ([1], 0.5, 0)]:
        with pytest.raises(ValueError):
            calibrate(v, a, d)
    with pytest.raises(ValueError):
        signals([[1, 4, 0, 0]], [2])
    with pytest.raises(ValueError):
        signals([[1, 0, 0, 0]], [4], [[0.4, np.nan, 0.3, 0.2]])
    with pytest.raises(ValueError):
        Screen("none", 0.3)
    with pytest.raises(ValueError):
        Screen("gate", 0.3, "unsupported")


class Predict:
    def predict_proba(self, x, thread_count):
        v = expit(-x[:, 0])
        return np.column_stack([1 - v, v])


@pytest.mark.parametrize(
    "family,price,mode",
    list(
        product(
            ["gate", "equal", "first", "second", "gap"],
            [-np.inf, 0.15, 0.4, 0.7, np.inf],
            ["joint", "beam1", "beam2"],
        )
    ),
)
def test_observation_paths(family, price, mode):
    n = 113
    rng = np.random.default_rng(873)
    p = np.sort(rng.normal(size=(n, 4)), axis=1)[:, ::-1]
    widths = rng.integers(1, 5, size=n)
    tiny = rng.normal(size=p.shape)
    large = rng.normal(size=(n, 4, 2))
    valid = np.arange(4)[None, :] < widths[:, None]
    small = np.zeros_like(valid)
    big = np.zeros_like(large, bool)

    def little(i, j):
        assert valid[i, j].all() and not small[i, j].any()
        assert len(set(zip(i, j, strict=True))) == len(i)
        small[i, j] = True
        return tiny[i, j]

    def high(i, j, d):
        assert valid[i, j].all() and not big[i, j, d].any()
        big[i, j, d] = True
        return large[i, j, d]

    teacher = Rule(3.0, 0.1, 1.3, 4.0, 0.2, 1.5, -1.25, 2)
    models = [Predict(), Predict()]
    config = Screen(family, price, mode)
    out = screen(p, widths, little, high, models, teacher, config)
    a, s = proposal(family, models, p, widths)
    b, t = proposal(family, models, p, widths, tiny)
    full = complete(p, widths, tiny, large, teacher) if mode == "joint" else 4
    expected = np.where(widths == 1, 0, np.where(s < price, a, np.where(t < price, b, full)))
    np.testing.assert_array_equal(out.chosen, expected)
    levels = np.where(widths == 1, 0, np.where(s < price, 1, np.where(t < price, 2, 3)))
    np.testing.assert_array_equal(out.stage, levels)
    np.testing.assert_array_equal(out.small, small)
    np.testing.assert_array_equal(out.big, big)
    assert not small[levels <= 1].any() and not big[levels < 3].any()
    assert not (small & ~valid).any()
    assert out.base == (teacher.base if mode == "joint" else mode)
