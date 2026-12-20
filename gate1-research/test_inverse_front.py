"""Forward-search invariants and unchanged paid observations."""

import inverse_front as f
import numpy as np
import pytest
from front_write import replace_rows
from inverse_repair import order


def test_prefix():
    rows = np.array([5, 1, 6, 3])
    a = np.ones(8)
    b = a.copy()
    b[[1, 6]] = 0.0
    options = list(f.masks(rows, a, b, "both"))
    assert [k for k, _ in options] == ["filter", "prefix", "prefix", "prefix"]
    assert options[0][1].tolist() == [1, 6]
    for j, (_, t) in enumerate(options[1:], 1):
        np.testing.assert_array_equal(t, rows[:j])


def test_nonfinite():
    with pytest.raises(ValueError):
        f.row_sse(np.zeros((1, 1)), np.array([[np.inf]]))
    with pytest.raises(ValueError):
        f.row_sse(np.zeros(4), np.zeros(4))
    with pytest.raises(ValueError):
        list(f.masks(np.array([1]), np.zeros(2), np.ones(2), "anything"))


def test_strict_decrease(monkeypatch):
    directions = np.eye(2)
    monkeypatch.setattr(f, "embeddings", lambda m: directions)
    monkeypatch.setattr(f, "context", lambda m, x: x.copy())
    monkeypatch.setattr(f, "best_changes", lambda v, idx, g, rows, k: (1 - idx[rows])[:, None])
    initial = np.zeros(4, int)
    target = np.array([1, 1, 0, 0])
    h = directions[target].copy()
    h[2:, 0] -= 0.01
    y, log = f.optimize(h, None, dict(inverse=directions), initial, "linear")
    np.testing.assert_array_equal(y, target)
    assert log["attempts"][0]["accepted"] == 2
    assert log["attempts"][-1]["accepted"] == 0
    assert log["initial_sse"] > log["final_sse"] > 0
    assert np.all(initial == 0)
    y, log = f.optimize(directions[initial], None, {}, initial)
    assert log["calls"] == 1 and not log["attempts"]


def test_gap_can_miss():
    z = np.r_[np.linspace(10, 9, 13), np.linspace(8, 7, 6), np.ones(14)]
    rows, probes = order(z[:, None])
    assert probes[0] == 19 and 13 not in probes
    assert 13 in {len(j) for _, j in f.masks(rows, z, z, "prefix")}


def test_no_idle_rewrite():
    g = np.arange(6)
    x = np.arange(18, dtype=float).reshape(6, 3)
    a, b = replace_rows(g, x, None, g, g, None, None)
    np.testing.assert_array_equal(g, a)
    np.testing.assert_array_equal(x, b)
    assert not np.shares_memory(g, a)
    assert not np.shares_memory(x, b)


def test_replace_moves_only_difference():
    g = np.array([0, 0, 0])
    x = np.zeros((3, 2))
    directions = np.r_[np.zeros((1, 4)), np.eye(4)]
    p = dict(
        groups=np.array([[1, 2], [3, 4]]),
        valid=np.ones((2, 2), bool),
        basis=np.stack([np.eye(2)] * 2),
    )
    a, b = replace_rows(
        g, x, np.zeros((3, 4)), np.array([2, 1, 2]), np.array([2, 4, 2]), directions, p
    )
    assert a.tolist() == [0, 1, 0]
    np.testing.assert_allclose(b, [[0, 0], [0, 1], [0, 0]], atol=1.0e-6)
