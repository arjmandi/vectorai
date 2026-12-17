import numpy as np
import pytest

from src.voice_transport import at, balance, columns, estimate, field, gaps, kl


@pytest.mark.parametrize("seed", range(16))
def test_laws(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed * 3
    x = rng.normal(size=(n, n)) * 2.2
    h = rng.normal(size=x.shape) * 1.4
    h[:, ::3] = 0
    a = balance(x, tol=1e-13)
    b = balance(x + h, a.u, tol=1e-13)
    d = b.score - a.score
    np.testing.assert_allclose(np.log(a.prob.diagonal()).sum(), a.score, atol=2e-10)
    r = estimate(a, h)
    q, _ = columns(np.log(a.prob) + h)
    assert d - r["floor"] == pytest.approx(kl(b.prob, q), abs=3e-10)
    assert r["slope"] - d == pytest.approx(kl(a.prob, b.prob), abs=3e-10)
    assert 0 <= r["slope"] - r["floor"] + 1e-11 <= r["width"] + 1e-10
    independent = np.sum([gaps(a.prob[:, i], h[:, i][None], i) for i in range(n)], axis=0).ravel()
    np.testing.assert_allclose(independent, [r["floor"], r["slope"]], atol=1e-11)
    for u in (rng.normal(size=n), a.u, rng.uniform(-8, 8, n)):
        trial = at(x, u)
        assert abs(kl(a.prob, trial.prob) - (a.score - trial.score)) < 2e-9
        assert trial.score - 1e-10 <= a.score <= trial.score + trial.bound + 1e-10
        limit = estimate(trial, h)
        assert limit["lower"] - 1e-9 <= d <= limit["upper"] + 1e-9
    t = field(a.prob, h)
    eps = 2.5e-5
    lo = balance(x - eps * h, a.u, tol=1e-13)
    hi = balance(x + eps * h, a.u, tol=1e-13)
    np.testing.assert_allclose((hi.prob - lo.prob) / (2 * eps), t, rtol=7e-6, atol=3e-9)
    assert np.max(abs(t.sum(0))) + np.max(abs(t.sum(1))) < 1e-10
    assert np.sum(h * t) == pytest.approx(np.sum(t * t / a.prob), abs=1e-9)
    assert (hi.score - lo.score) / (2 * eps) == pytest.approx(r["slope"], abs=2e-7)
    v = rng.uniform(-32, 32, n)
    w = rng.uniform(-32, 32, (n, 1))
    same = balance(x + v + w, tol=1e-12)
    np.testing.assert_allclose(a.prob, same.prob, atol=1e-9)
    assert same.score == pytest.approx(a.score, abs=1e-9)
    assert estimate(a, np.broadcast_to(v, h.shape))["width"] == 0


def test_extreme_and_bad():
    r = balance(np.array([[16.0, 0], [0, 16.0]]))
    assert r.iterations == 0
    for v in (np.zeros((2, 3)), np.zeros((1, 1)), np.array([[np.inf, 0.0], [0, 3]])):
        with pytest.raises(ValueError):
            balance(v)
    with pytest.raises(ArithmeticError):
        balance(np.array([[2.0, 2.0], [0.0, 0.0]]), limit=1)
    with pytest.raises(ValueError):
        field(np.ones((2, 2)), np.zeros((2, 2)))
