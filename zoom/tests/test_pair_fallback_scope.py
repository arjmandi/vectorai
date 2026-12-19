"""Checks on the common feasible fixed-policy certificate."""

import numpy as np
import pytest

from src.pair_fallback_scope import bound_gain, confidence, totals, witnesses
from src.pair_release import REPS


def test_loss_units():
    off = np.array([True, False, True])
    assert np.array_equal(totals(np.array([1, 2, 0]), off), [2, 3, 0, 1])


def test_common_policy_and_hard_case_witness():
    off = np.array([False, False, True, True])
    y = np.array([[0, 2], [2, 2], [1, 1], [0, 0]])
    steps = np.array([[0, 0, 0, 1]])
    x = list(witnesses("test", y, off, steps, dict(final=np.array([2, 2, 2, 1]))))
    assert x[1]["cheap_index"] == 1 and x[1]["fraction"] == "24/25"
    assert x[3]["fraction"] == "49/50"
    assert x[0]["fraction"] == x[2]["fraction"] == "1"
    all_better = list(witnesses("test", y, off, steps, dict(final=np.array([0, 0, 0, 0]))))
    assert all(r["work"] == 0 for r in all_better)


def test_refuse_joint_claim_without_single_witness():
    # Switch from one exact to three one-item matches. No common maximizer.
    off = np.array([False, True, True])
    y = np.array([[2, 1], [0, 1], [0, 1]])
    steps = np.array([[0, i, 0, 1] for i in range(3)])
    # With all 2s as target, the worst separate loss is 2/3 (exact),
    # attained also by the first cheap setting. Use a target with more partials.
    ref = np.array([2, 2, 1])
    with pytest.raises(ValueError):
        list(witnesses("test", y, off, steps, dict(final=ref)))


def test_gain_and_widths_shared():
    best = np.array([[0.9, 0.8]])
    ref = np.array([[0.8, 1.0]])
    assert np.allclose(
        bound_gain(best, ref, np.array([[0, 0.5, 1.0]])), [[[0.9, 0.8], [0.9, 0.9], [0.9, 1.0]]]
    )
    x = np.zeros((REPS + 1, 3, 2))
    x[1:, 1, 0] = 0.5
    lo, hi = confidence(x, (1, 2))
    assert np.all(lo == -0.5) and np.all(hi == 0.5)
