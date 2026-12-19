"""Checks on simultaneous title resampling and the reuse of a single direct rule."""

import numpy as np

from src.book_roots_report import group_by_title, progress, trajectories, weights


def test_equal_title_weights_and_members():
    x = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    _, j, n, q = weights(np.array([2, 2, 3, 3, 3]))
    y = group_by_title(x, j, n)
    assert np.array_equal(y, [1.0, 0.0])
    assert np.all(q.sum(1) == 1) and q[0] @ y == 0.5
    assert np.unique(q @ y).tolist() == [0.0, 0.5, 1.0]


def test_best_rule_is_reselected_and_simultaneous():
    v = np.array(
        [
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.6, 0.6, 0.6]],
            [[0.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.6, 0.6, 0.6]],
        ]
    )
    *_, w = weights(np.array([0, 1]))
    lookup = trajectories(
        v, ["a", "b", "model"], {"test": np.array([2]), "best": np.array([0, 1])}, w
    )
    names, q = lookup["best"]
    assert names == ["a", "b", "b", "per_level", "b"]
    assert np.allclose(q[0], [0.5, 0.5, 0.5, 0.5, 1 / 3])
    assert np.all(q[:, 3] >= q[:, 4] - 1e-14)
    for k in (0, 1, 2):
        votes = w[:, 0] == k / 2
        expected = np.einsum("i,ijk->jk", [k / 2, 1 - k / 2], v[:, :2])
        assert votes.any() and np.allclose(q[votes, :3], expected.max(0))
    effects = list(progress(lookup["test"], lookup["best"], dict(schedule="short"), 3))
    assert len(effects) == 5 and abs(effects[0]["gain_pp"] - 10) < 1e-10
    assert effects[0]["wins_all"] < effects[0]["wins"]
    assert effects[0]["simultaneous_lo"] <= effects[0]["lo_pp"]
