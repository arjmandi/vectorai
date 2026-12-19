from itertools import combinations

import numpy as np
import pytest
from rapidfuzz.distance import LCSseq

from src.draft import links, longest, normalize, rewards, unordered
from src.native import extension


def enumerate_paths(x, y, owner, raw, join):
    z = 0.0
    moments = np.zeros((len(x), 3))
    for k in range(min(len(x), len(y)) + 1):
        for a in combinations(range(len(x)), k):
            for b in combinations(range(len(y)), k):
                if any(x[i] != y[j] for i, j in zip(a, b, strict=True)):
                    continue
                seen = set()
                state = np.zeros_like(moments)
                power = 0.0
                for t, (i, j) in enumerate(zip(a, b, strict=True)):
                    state[i, 0] = 1.0
                    power += raw[i]
                    if owner[i] not in seen:
                        seen.add(owner[i])
                        state[i, 1] = 1.0
                    if t and a[t - 1] + 1 == i and b[t - 1] + 1 == j:
                        state[i - 1, 2] = 1.0
                        power += join[i - 1]
                weight = np.exp(power)
                z += weight
                moments += weight * state
    return np.log(z), moments / z


@pytest.mark.parametrize("seed", range(140))
def test_exact_posterior(seed):
    rng = np.random.default_rng(seed)
    n, m = rng.integers(0, 8, size=2)
    a = max(1, seed % 6)
    x = rng.integers(a, size=n)
    y = rng.integers(a, size=m)
    owner = rng.integers(3, size=n).cumsum()
    raw = rng.normal(size=n)
    edge = rng.uniform(0, 4, size=max(0, n - 1)) * (seed % 3 > 0)
    expected, z = enumerate_paths(x, y, owner, raw, edge)
    real, mass, occ = extension("draft").marginals(x, y, owner, raw, edge)
    assert real == pytest.approx(expected, abs=5.0e-13)
    np.testing.assert_allclose(mass, z, rtol=3.0e-12, atol=5.0e-13)
    assert occ == (x[:, None] == y[None, :]).sum()


@pytest.mark.parametrize("seed", range(24))
def test_gradient(seed):
    rng = np.random.default_rng(515 + seed)
    x, y = rng.integers(5, size=75), rng.integers(5, size=41)
    q = np.arange(len(x))
    u = rng.normal(size=len(x))
    g = rng.uniform(1.0, 2.0, len(x) - 1)
    v = rng.normal(size=u.shape)
    e = rng.normal(size=g.shape)

    def score(step):
        return extension("draft").marginals(x, y, q, u + v * step, g + e * step)

    _, p, _ = score(0.0)
    h = 1.0e-5
    empirical = (score(h)[0] - score(-h)[0]) / (2 * h)
    analytic = v @ p[:, 0] + e @ p[:-1, 2]
    assert empirical == pytest.approx(analytic, abs=2.0e-8)


def test_empty_ties_repeated_and_huge():
    m = links([["a"], ["a"]], ["a", "a"], weight=1.0, adjacent=1.0, repeat=0.0)
    assert m.log_z == pytest.approx(np.log(6.0))
    assert m.occurrences == 4
    np.testing.assert_allclose(m.scores, [[0.5, 0.5, 1 / 6, 1], [0.5, 0.5, 0, 1]])
    x = links([["a", "a"]], ["a", "a"], weight=1.0, adjacent=1.0, repeat=0.0)
    np.testing.assert_allclose(x.scores, [[1.0, 5 / 6, 0.0, 2.0]])
    assert links([[], [], []], []).log_z == 0.0
    out = links([["a"]] * 1700, ["a"] * 80, weight=1.0e7, adjacent=10, repeat=0)
    assert out.log_z > 1000
    assert 79 <= out.scores[:, 0].sum() <= 80.0001
    assert np.isfinite(out.scores).all()
    no = links([["a"], [], ["b"]], ["a", "b"])
    assert no.scores[0, 2] == 0.0


@pytest.mark.parametrize("seed", range(37))
def test_word_metrics(seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 9, size=29).astype(str).tolist()
    b = rng.integers(0, 9, size=13).astype(str).tolist()
    w = [a[:5], a[5:12], [], a[12:16], a[16:19], a[19:]]
    e = longest(w, b)
    assert e[:, 0].sum() == LCSseq.similarity(a, b)
    u = unordered(w, b)
    assert u[:, 0].sum() == pytest.approx(sum(min(a.count(t), b.count(t)) for t in set(a)))
    for method in ("overlap", "counts", "longest", "loose", "chain", "exact_run"):
        out = rewards(w, b, method)
        assert np.all(out >= 0.0) and np.all(out[:, 1:3] <= 1.0 + 1.0e-10)
    terms = normalize("They called X-3. It wasn't pending.")
    assert terms[2] == ["x", "3"]


def test_bad_input():
    for opts in (dict(weight=0), dict(adjacent=0.1), dict(repeat=-1)):
        with pytest.raises(ValueError):
            links([["x"]], ["x"], **opts)
    with pytest.raises(ValueError):
        extension("draft").marginals([1, 1], [1], [2, 1], [1.0, 1.0], [0.0])
    with pytest.raises(ValueError):
        extension("draft").marginals([1, 1], [1], [1, 1], [1.0, 1.0], [-1.0])
    with pytest.raises(ValueError):
        extension("draft").marginals([1, 1], [1], [1, 1], [1.0], [0.0])
    with pytest.raises(ValueError):
        extension("draft").marginals([1], [1], [0], [np.inf], [])
