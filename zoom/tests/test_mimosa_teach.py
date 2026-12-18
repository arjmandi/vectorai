from types import SimpleNamespace

import numpy as np
import pytest

from src.mimosa_teach import FEATURES, RIDGE, combine, response, solve, targets


def test_two_sources_carry_fractional_mass():
    y = response(17, [(1, 6, 0.25), (6, 11, 0.75)])
    assert len(FEATURES) == 11 and np.allclose(y[:, :2].sum(0), 1)
    assert np.all(y[:, -1] == 1) and y[:, 2].sum() == 5 and y[:, 3].sum() == 2.5
    assert np.allclose(y[10, 4], 0.25 * np.exp(-9 / 4) + 0.75 * np.exp(-4 / 4))
    assert np.allclose(y[2, 9], 0.25 * np.exp(-3 / 64) + 0.75 * np.exp(-8 / 64))


def test_training_only_no_injection_or_window_reset():
    meta = np.array([[i, 0, 10, 0, 10] for i in range(150)])
    meta[0, 4] = 4
    meta = np.insert(meta, 1, [0, 0, 10, 4, 10], axis=0)
    d = SimpleNamespace(
        meta=meta,
        index=np.tile(np.arange(5), (30, 1)),
        positions=np.zeros(1500),
        words=np.r_[0, np.cumsum(meta[:, 4] - meta[:, 3])],
    )
    a = [[(2, 7, 0)], [(1, 6, 6)]] + [[]] * 28
    b = [[], [], [(0, 1, 1), (0, 1, 2)]] + [[]] * 27
    y, rows, items = targets(d, a, b)
    assert y[:, 0].sum() == 1 and y[:, 11].sum() == 2
    assert y[4, 2] == 1 and rows[0]["across"] == 1 and rows[0]["miss"] == 1
    assert rows[1]["multiple"] == 1 and len(items) == 4
    with pytest.raises(ValueError):
        targets(d, a, a)


def test_pooled_lstsq_and_book_exclusion():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(3, 24, 8)) + 3
    x = np.concatenate([x, np.ones((3, 24, 1))], axis=2)
    y = rng.normal(size=(3, 24, 5))
    pairs = [((a.T @ a)[None], (a.T @ b)[None]) for a, b in zip(x, y, strict=True)]
    beta, stats = combine(pairs, 1)
    p, q = x[[0, 2]].reshape(48, 9), y[[0, 2]].reshape(48, 5)
    alpha = RIDGE * np.var(p[:, :-1], axis=0).mean()
    reg = np.eye(9)[:8] * np.sqrt(alpha * 48)
    fit = np.linalg.lstsq(np.vstack([p, reg]), np.vstack([q, np.zeros((8, 5))]), rcond=None)[0]
    assert np.allclose(beta[0], fit) and np.isclose(stats[0][1], alpha)
    assert np.allclose(solve(p.T @ p, p.T @ q)[0], fit)
    pairs[1][1][:] = np.nan
    assert np.array_equal(combine(pairs, 1)[0], beta)
