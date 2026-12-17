import numpy as np
import pytest

from src.bend import (
    DEPTH,
    DIM,
    PIECES,
    RANK,
    STEPS,
    TRIALS,
    Curve,
    Source,
    arrays,
    coefficients,
    enclose,
    halves,
)
from src.native import extension
from src.orient import normalize, stop
from src.orient_compare import raw_scores


def fixtures():
    rng = np.random.default_rng(180309)
    ans = []
    for n in (33, 75, 43, 61, 11, 94, 58):
        ans.append(
            Source(
                normalize(rng.normal(size=(n, DIM))),
                rng.integers(1, 200, n),
                rng.uniform(-3.0, 3.0, n),
            )
        )
    t = np.linspace(0, 4, 97)
    z = normalize(rng.normal(size=(len(t), DIM)))
    z[::4] = ans[0].full(t[::4])
    return ans, t, z


@pytest.mark.parametrize("adaptive", [False, True])
def test_points(adaptive):
    core = extension("bend")
    cs, t, z = fixtures()
    b, p = arrays(cs)
    truth = raw_scores(cs, t, z)
    selected, bill, scores = core.point(t, z, b, p, adaptive)
    vals, lo, hi = (
        np.stack(x, axis=1)
        for x in zip(
            *(Curve(a, row).depths(t, z) for a, row in zip(b, p, strict=True)), strict=True
        )
    )
    if adaptive:
        eligible, paid, depth, _ = stop(lo, hi)
    else:
        eligible = hi[:, :, -1] >= lo[:, :, -1].max(1, keepdims=True)
        paid = np.full(len(z), len(cs) * RANK)
        depth = np.full(len(z), RANK)
    np.testing.assert_array_equal(selected, eligible)
    np.testing.assert_array_equal(bill, np.stack([paid, depth], axis=1))
    value = vals[np.arange(len(t)), :, depth - 1]
    assert np.max(abs(value[selected] - scores[selected])) < 1e-10
    assert np.all(selected[np.arange(len(t)), truth.argmax(1)])
    with pytest.raises(ValueError):
        core.point(t * 2, z, b, p, adaptive)
    with pytest.raises(ValueError):
        core.point(t, z, b[:, :-1], p, adaptive)


def test_comparison():
    cs, t, z = fixtures()
    core = extension("bend")
    for k in TRIALS:
        weights = coefficients(cs, k)
        p = np.polynomial.chebyshev.chebvander(t / 2 - 1, k - 1)
        score = np.einsum("md,nkd,mk->mn", z, weights, p, optimize=True)
        assert np.max(abs(score - core.direct(t, z, weights))) < 1e-10
        raster = core.raster(len(t), z, weights)
        ref = (z @ weights.reshape(-1, DIM).T).reshape(len(t), len(cs), k)
        np.testing.assert_array_equal((ref @ p.T).argmax(1), raster)
    with pytest.raises(ValueError):
        core.raster(1, z, weights)


@pytest.mark.parametrize("active", [False, True])
def test_partition(active):
    cs, t, z = fixtures()
    b, p = arrays(cs)
    z = z[:12]
    core = extension("bend")
    level = DEPTH if active else 3
    ptr, rows, counts = core.path(z, b, p, level, active)
    assert rows.shape == (ptr[-1], 5)
    assert counts.shape == (len(z), level + 1, 2)
    if not active:
        assert np.all(counts[:, -1, 0] == PIECES * 2**level)
        assert np.all(counts[:, -1, 1] == len(cs) * PIECES * 2**level)
    full = np.stack([c.full(t) for c in cs])
    exact = np.einsum("qd,nkd->qkn", z, full).argmax(2)
    answered = core.lookup(len(t), ptr, rows)
    assert np.all((answered < 0) | (answered == exact))
    for q, (start, end) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
        subset = rows[start:end]
        assert subset[0, 0] == 0 and subset[-1, 1] == STEPS
        assert np.array_equal(subset[1:, 0], subset[:-1, 1])
        midpoints = (subset[:, 1] + subset[:, 0]) * (2.0 / STEPS)
        votes = np.column_stack([c.full(midpoints) @ z[q] for c in cs]).argmax(1)
        assert np.all((subset[:, 2] == -1) | (votes == subset[:, 2]))
        assert np.all((subset[:, 2] >= 0) == (subset[:, 3] == 1))
        assert np.all(subset[:, 1] - subset[:, 0] == (1 << (DEPTH - subset[:, 4])))
        assert np.all((subset[:, 2] >= 0) | (subset[:, 4] == level))


def test_unbroken_tie():
    core = extension("bend")
    cs, _, z = fixtures()
    b, p = arrays([cs[0], cs[0]])
    ptr, rows, counts = core.path(z[:1], b, p, 4, True)
    assert ptr[-1] == PIECES * 16
    assert np.all(rows[:, 2] == -1)
    assert np.all(counts[:, :, 1] == 2 * counts[:, :, 0])
    assert np.all(core.lookup(33, ptr, rows) == -1)
    with pytest.raises(ValueError):
        core.path(z, b, p, -1, True)
    with pytest.raises(ValueError):
        core.path(z, b, p, 13, True)
    with pytest.raises(ValueError):
        core.lookup(90, np.array([0, 5], dtype="i"), rows)


def test_single_switch_away_from_centres():
    # The second chapter always points along the diagonal. The first rotates
    # from the x to the y axis. At t=1 it also points along that diagonal.
    core = extension("bend")
    v = np.eye(2, DIM)
    c = Source(v, np.array([np.exp(1.0), 1.0]), np.array([-0.5, 0.5]))
    d = Source(v, np.ones(2), np.zeros(2))
    b, p = arrays([c, d])
    z = np.eye(1, DIM)
    ptr, rows, _ = core.path(z, b, p, DEPTH, True)
    y = core.lookup(513, ptr, rows)[0]
    assert y[0] == 0 and y[-1] == 1 and y[128] == -1
    assert np.all(y[:128] == 0) and np.all(y[129:] == 1)
    # Verify an independently subdivided proof at the same or finer nodes.
    for a, _, w, _, depth in rows:
        loc = a // (1 << DEPTH)
        v = list(p[:, loc])
        for j in range(depth):
            bit = (a >> (DEPTH - 1 - j)) & 1
            v = [halves(h)[bit] for h in v]
        bounds = [enclose(h, r @ z[0]) for h, r in zip(v, b, strict=True)]
        if w >= 0:
            assert bounds[w][0] > bounds[1 - w][1]
