import itertools

import numpy as np
import pytest

from src.coalition import Distribution
from src.review_value import Regressor, expected, law, observations


@pytest.mark.parametrize("seed", range(80))
def test_late_expectation(seed):
    rng = np.random.default_rng(seed)
    n, m, b = 4, 7, 2
    z = rng.normal(size=(n, m)) * 7
    pairs = [(t, h) for t in range(1, 5) for h in range(t + 1)]
    a = np.zeros((n, 5, 5))
    for t, h in pairs:
        a[:, t, h] = rng.random(n)
    a /= a.sum((1, 2), keepdims=True)
    mask = rng.random((n, 3, 4, m)) > rng.random()
    dom = law(z, a)
    if seed % 2:
        w = rng.random((n, b, m))
        q = rng.random((n, 5, b))
        dom = Distribution.from_components(w, a, q / q.sum(2, keepdims=True))
    full, fraction = expected(dom, mask)
    u, v = np.zeros_like(full), np.zeros_like(fraction)
    for i in range(n):
        for j in range(dom.w.shape[1]):
            for h in range(1, 5):
                sets = np.array(list(itertools.combinations(range(m), h)))
                w = dom.w[i, j, sets].prod(1)
                w /= w.sum()
                cover = mask[i][..., sets].sum(-1)
                for t in range(h, 5):
                    p = w * dom.topic[i, t, j] * a[i, t, h]
                    u[i] += (cover == t) @ p
                    v[i] += cover @ p / t
    np.testing.assert_allclose(full, u, atol=1.0e-12, rtol=0)
    np.testing.assert_allclose(fraction, v, atol=1.0e-12, rtol=0)


def test_one_batch():
    rng = np.random.default_rng(413)
    z = rng.normal(size=(8, 512))
    k = np.stack([rng.permutation(512)[:96] for _ in z])
    tokens = rng.integers(10, 380, size=k.shape)
    words = rng.integers(1, 900, size=z.shape)
    length = rng.integers(1, 100, size=len(z))
    t = (z, words, k, tokens, length)
    a, s = observations(*t)
    change = rng.normal(size=(8, 8))
    b, r = observations(*t, prior=change)
    assert a.shape[0] == b.shape[0] and b.shape[1] > a.shape[1]
    assert s.shape == r.shape and not np.allclose(s, r)
    for i in range(len(t[0])):
        x, y = observations(*(v[i : i + 1] for v in t), prior=change[i : i + 1])
        np.testing.assert_allclose(x[0], b[i], atol=1.0e-10)
        np.testing.assert_allclose(y[0], r[i], atol=1.0e-10)
    with pytest.raises(ValueError):
        observations(*t, prior=z)
    with pytest.raises(ValueError):
        observations(*t, prior=change[:, :7])


@pytest.mark.parametrize("kind", ["ridge", "mean"])
def test_save(tmp_path, kind):
    rng = np.random.default_rng(212)
    a = rng.normal(size=(17, 9))
    x = rng.random((17, 36))
    trial = Regressor(kind).fit(x, a)
    trial.dump(tmp_path / "reward")
    other = Regressor.load(kind, tmp_path / "reward")
    np.testing.assert_allclose(trial.predict(x), other.predict(x))
