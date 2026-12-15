from itertools import product

import numpy as np
import pytest

from src.reveal import Session
from src.reveal_audit import Range, audit, guard


def sample(seed, n):
    rng = np.random.default_rng(seed)
    nodes = [0, 0.37, 0.69, 1.0]
    u, g = [rng.normal(size=(k, 4)) for k in (n, n - 1)]
    if seed % 3 == 0:
        u, g = u.round(), g.round()
    if seed % 2:
        g = abs(g)
    a, b = rng.random((2, n - 1)) < 0.32
    return Session(nodes, u, g, a, b)


def discrete(s, grid):
    """Independently optimize prefix and suffix on a finite set with explicit transitions."""
    n = len(s.site)
    m = len(grid)
    entries = np.vstack((s.site, s.pair))
    values = np.zeros((len(entries), m))
    for j in range(len(s.knots) - 1):
        a, b = s.knots[j : j + 2]
        width = b - np.clip(grid, a, b)
        values += np.outer(entries[:, j + 1], width) + np.outer(
            entries[:, j] - entries[:, j + 1], 0.5 * width**2 / (b - a)
        )
    pre = values[:n].copy()
    post = pre.copy()
    ix = np.arange(m)
    mask = ix[:, None] < ix[None]
    join = np.maximum.outer(ix, ix)

    def edge(i):
        bonus = values[n + i, join]
        bonus[(s.right[i] & mask) | (s.left[i] & mask.T)] = -np.inf
        return bonus

    for i in range(1, n):
        pre[i] += np.max(pre[i - 1, :, None] + edge(i - 1), axis=0)
        post[n - 1 - i] += np.max(post[n - i, None, :] + edge(n - 1 - i), axis=1)
    return pre + post - values[:n]


def candidate_times(s):
    k = s.knots
    out = list(k) + [0.23, 0.86]
    n = len(s.site)
    for i in range(n):
        for j in range(i, n):
            for left, r in product(range(1 + (i > 0)), range(1 + (j < n - 1))):
                y = s.site[i : j + 1].sum(0) + s.pair[i - left : j + r].sum(0)
                hit = y[1:] * y[:-1] < 0
                out.extend(k[:-1][hit] - y[:-1][hit] * np.diff(k)[hit] / np.diff(y)[hit])
    return np.unique(out)


@pytest.mark.parametrize("seed", range(77))
def test_exact_conditional_extrema(seed):
    s = sample(seed, 1 + seed % 5)
    z = s.solve()
    grid = candidate_times(s)
    maxes = discrete(s, grid)
    assert np.max(maxes) == pytest.approx(z.utility, abs=1e-8)
    a = audit(s, z.release, [0, 0.02], pad=1e-10)
    assert np.max(abs(a.upper - z.utility)) < 1e-9
    for index, (cost, b) in enumerate(zip((0, 0.02), a.bands, strict=True)):
        for i, row in enumerate(maxes):
            hits = grid[row >= z.utility - len(s.site) * cost - 1e-11]
            assert min(hits) >= b.earliest[i] - 1e-8
            assert max(hits) <= b.latest[i] + 1e-8
            if index == 0:
                # The only slack in the uncompressed pass is the numerical cushion.
                assert min(hits) - b.earliest[i] < 0.002
                assert b.latest[i] - max(hits) < 0.002


@pytest.mark.parametrize("seed", range(90))
def test_coarse_and_checkpoint(seed):
    s = sample(seed, 1 + seed % 27)
    n = len(s.site)
    real = s.solve()
    checkpoints = []
    for stride in {1, n, int(np.sqrt(n))}:
        output = guard(s, 0.4, 2)
        point, upper = output.audit(s)
        a = audit(s, output.plan.release, [0.0, 0.1], 0.4, after=2, stride=stride)
        assert np.min(a.upper) >= real.utility - 1e-9
        assert np.max(a.upper) <= real.utility + a.loss_bound + 1e-9
        assert upper >= real.utility - 1e-9 >= point - 1e-8
        assert a.bands[0].covers(real.release)
        assert a.bands[0].covers(output.plan.release)
        assert a.updates == 2 * n + stride * ((n - 1) // stride)
        checkpoints.append(a)
    for a in checkpoints[1:]:
        assert np.array_equal(a.upper, checkpoints[0].upper)
        assert np.array_equal(a.bands[1].latest, checkpoints[0].bands[1].latest)
    b = a.bands[1]
    z = discrete(s, s.knots)
    for i, row in enumerate(z):
        hits = s.knots[row >= point - 0.1 * n - 1e-12]
        if len(hits):
            assert b.earliest[i] <= min(hits) + 1e-9 and b.latest[i] >= max(hits) - 1e-9


@pytest.mark.parametrize("seed", range(38))
def test_capped_screen(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 6, (5, 11)) / 5
    b = Range(x.min(0), x.max(0))
    assert b.peak() == max(((b.earliest <= t) & (t < b.latest)).sum() for t in np.arange(6) / 5)
    for cap, t in product([0, 2, 7, 10, 11, 45, None], np.arange(6) / 5):
        forced, possible = b.screen(t, cap)
        assert np.all(~forced | possible)
        for row in x:
            visible = row <= t
            if cap is not None and visible.sum() > cap:
                visible &= row < sorted(row)[cap]
            assert np.all(~forced | visible) and np.all(~visible | possible)


def test_disjoint_ties_and_singleton():
    s = Session([0, 1], [[1, -1]])
    x = audit(s, [1.0], pad=0.0).bands[0]
    assert x.earliest[0] == 0 and x.latest[0] == 1
    assert x.unresolved == 1.0
    s = Session([0, 1], [[-1, 1]])
    x = audit(s, [0.5], [0.09], pad=0.0).bands[0]
    assert x.earliest[0] == pytest.approx(0.2)
    assert x.latest[0] == pytest.approx(0.8)
    with pytest.raises(ValueError):
        x.screen(0.1, -2)
    for key in [dict(per_word=[-1]), dict(pad=np.nan), dict(stride=0), dict(tolerance=-1)]:
        with pytest.raises(ValueError):
            audit(s, [0.5], **key)
    with pytest.raises(ValueError):
        guard(s, after=0)
