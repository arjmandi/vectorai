import numpy as np
import pytest

from src.sentry_coin import certify
from src.sentry_value import Rules, field, learn, stationary


def examples(seed):
    rng = np.random.default_rng(seed)
    n, d = 38, 9
    x = rng.integers(-5, 5, (n, d))
    bad = rng.random((n, d)) < np.linspace(0.9, 0.1, d)
    saved = rng.integers(0, 200, (n, d))
    return x, bad, saved


@pytest.mark.parametrize("seed", range(120))
def test_sweep(seed):
    x, y, v = examples(seed)
    a = learn(x, y, v)
    for cut, count, gain in zip(a.cut, a.wrong, a.saved, strict=True):
        use = x >= cut
        picks = np.argmax(use, 1)
        ix = np.flatnonzero(use.any(1))
        assert count == y[ix, picks[ix]].sum()
        assert gain == v[ix, picks[ix]].sum()
    for both in (True, False):
        h = a.upper(both=both)
        assert np.all(np.diff(h.slopes) < 0)
        for rate in np.linspace(-500 if both else 0, 500, 37):
            k = np.searchsorted(-h.slopes, -rate)
            assert h.saved[k] - rate * h.wrong[k] == pytest.approx(np.max(a.saved - rate * a.wrong))


def solve(a, law, n, thresholds=None, block=1):
    p = np.array(law.probs)
    u = np.zeros(len(p) + 1)
    for count in range(n):
        change = u[:-1] - u[1:]
        values = (1 - p[:, None]) * a.saved - p[:, None] * a.wrong * change[:, None]
        if thresholds is None:
            if count % block == 0:
                index = values.argmax(1)
        else:
            index = np.array([np.flatnonzero(a.cut == c)[0] for c in thresholds[-count - 1]])
        u[:-1] += values[np.arange(len(p)), index] / a.n
    return u[0]


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("j,b", [(1, 1), (3, 1), (4, 2), (8, 2)])
def test_optimal(seed, j, b):
    a = learn(*examples(seed))
    length = 111
    law = certify(j, b, seed + 1)
    opt = solve(a, law, length)
    constant = stationary(a, law, length)
    vals = [solve(a, law, length, np.full((length, j), z)) for z in a.cut]
    assert constant.value == pytest.approx(max(vals))
    assert constant.value <= opt + 1e-8
    for pieces, block in [(1, 1), (1, 3), (1, 69), (2, 1), (7, 1)]:
        res = field(a, law, length, parts=pieces, width=block)
        assert res.value == pytest.approx(solve(a, law, length, res.cuts))
        assert res.value <= opt + 1e-8
        if pieces == 1 and block == 1:
            assert res.value == pytest.approx(opt)


def test_exact_dynamics():
    # A single action that is always worth trying.
    a = Rules(50, np.array([np.inf, 0.0]), np.array([0, 5]), np.array([0, 350]))
    p = certify(1, 1, 8)
    prob = p.probs[0]
    for k in (1, 2, 4, 8, 32, 128):
        r = field(a, p, 19, parts=k)
        rate = prob * 0.1
        factor = 7 * (1 - prob) / rate
        assert r.value == pytest.approx(factor * (1 - (1 - rate) ** 19))
        assert r.objective == pytest.approx(factor * (1 - (1 - rate / k) ** (k * 19)))
        assert np.all(r.cuts == 0.0)


def test_broken():
    x, y, z = examples(3)
    for triplet in [
        (x[:-1], y, z),
        (x, y.astype(int), z),
        (x, y, -z),
        (x.astype(float) * np.nan, y, z),
    ]:
        with pytest.raises(ValueError):
            learn(*triplet)
    a = learn(x, y, z)
    with pytest.raises(ValueError):
        field(a, certify(1, 1, 5), 10, parts=2, width=10)
