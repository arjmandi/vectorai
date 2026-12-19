import itertools

import numpy as np
import pytest

from src.alignment import conservative, integrate
from src.alignment_graph import Graph
from src.alignment_screen import Screen, envelope, tail_bounds
from src.edit_graph import Paths


def field(rng, n, k):
    t = np.triu(rng.random((n, k, k)), 1)
    t /= 1 + t.sum(-1, keepdims=True)
    return integrate(conservative(rng.random((n, k)), t))


@pytest.mark.parametrize("seed", range(50))
def test_grid_envelope(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.choice([4, 8, 16, 32]))
    x = field(rng, 1, k)[0]
    for r in [2**j for j in range(k.bit_length())]:
        h = k // r
        low, high = envelope(x, r)
        a, b = np.triu_indices(k + 1)
        u = np.arange(h)[:, None]
        # All shifts share the same random number for both coordinates.
        i, j = (a + u) // h, (b + u) // h
        assert np.all(high[i, j].mean(0) >= x[a, b] - 1.0e-12)
        np.testing.assert_array_equal(low, x[::h, ::h])
        if r == k:
            np.testing.assert_array_equal(low, high)
    w = rng.normal(size=7)
    a, b = tail_bounds(w)
    z = [
        np.dot(x, w)
        for x in itertools.combinations_with_replacement([0, 0.25, 0.5, 0.75, 1], len(w))
    ]
    np.testing.assert_allclose([a, b], [min(z), max(z)], atol=1.0e-13)


@pytest.mark.parametrize("seed", range(150))
def test_all_different_margins_and_signs(seed):
    rng = np.random.default_rng(seed)
    n = 10
    k = int(rng.choice([4, 8, 16, 32]))
    levels = [
        [
            tuple(sorted(rng.choice(n, size=rng.integers(0, max_units + 1), replace=False)))
            for _ in range(m)
        ]
        for m, max_units in zip([11, 12, 16], [1, 5, 10], strict=True)
    ]
    # Ensure at least one path independent of the random draw.
    levels[0][0] = ()
    levels[1][0] = ()
    g = Graph.build(levels, n)
    if seed % 3 == 0:
        a, b = (rng.random(shape) < 0.2 for shape in [(11, 12), (12, 16)])
        a[-1, -1] = b[-1, -1] = True
        g.paths = Paths(a, b)
    count = int(rng.choice([1, 2, 3]))
    t = [field(rng, 3 * n, k).reshape(3, n, k + 1, k + 1) for _ in range(count)]
    weights = rng.normal(size=(count, 3, k.bit_length()))
    weights[rng.random(size=weights.shape) < 0.5] = 0
    base = [rng.normal(size=m) * rng.choice([0, 0.001, 100]) for m in g.paths.size]
    factor = [rng.random(size=m) for m in g.paths.size]
    trial = Screen.from_graph(g, t, weights, base, factor).verify()
    exact = [x.copy() for x in base]
    for b, signals in enumerate(t):
        for j in range(k.bit_length()):
            for u, raw in enumerate(g.match(signals, 2**j)):
                exact[u] += weights[b, u, j] * (factor[u] * raw)
    want = g.paths.best(exact)
    for name in ("overlap", "interpolate", "dense"):
        for j in range(k.bit_length() - 1) if name != "dense" else [k.bit_length() - 1]:
            for jump in (False, True):
                d = trial.run(2**j, name, jump, seed % 2 == 1)
                np.testing.assert_allclose(
                    g.paths.value(exact, d["path"]),
                    g.paths.value(exact, want),
                    rtol=0,
                    atol=1.0e-10,
                )
                assert want == d["path"]


def test_reuse_and_break_ties():
    g = Graph.build([[(), (0,)], [(0, 1), (0, 1), (0, 2)], [(0, 1, 2), (0, 1, 2, 3), (0, 2, 3)]], 4)
    t = np.zeros((3, 4, 9, 9))
    weights = np.ones((1, 3, 4))
    a = [np.zeros(m) for m in g.paths.size]
    f = [np.ones(m) for m in g.paths.size]
    probe = Screen.from_graph(g, [t], weights, a, f).verify()
    dense = probe.run(reuse=False)
    assert dense["path"] == (0, 0, 0)
    for args in ({}, dict(kind="overlap", start=1), dict(kind="interpolate", start=2, jump=False)):
        selected = probe.run(**args)
        assert selected["path"] == dense["path"]
        assert selected["shared"] > 0
    with pytest.raises(ValueError):
        probe.run(start=3, kind="overlap")
    with pytest.raises(ValueError):
        probe.run(start=2)
    with pytest.raises(ValueError):
        probe.run(padding=-1)
    with pytest.raises(ValueError):
        envelope(t[0, 0], 3)
    with pytest.raises(ValueError):
        envelope(t[0], 8)
    t[0, 0, 0, 2] = np.nan
    with pytest.raises(ValueError):
        probe.verify()
