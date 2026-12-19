"""Independent checks for the continuum of cheap policies and the work hull."""

import numpy as np
from scipy.optimize import linprog

from src.pair_fallback_report import hull, margin_stats, peak, required, transform, weights
from src.pair_release import REPS


def test_peak_at_shared_knot_cannot_cherry_pick_success():
    y = transform(np.array([[0, 2, 1], [2, 0, 1], [1, 1, 2]]))
    steps = np.array([[0, 0, 0, 1], [0, 1, 0, 1], [1, 2, 0, 2], [2, 0, 1, 2]])
    votes = np.array([[1.0, 1.0, 1.0], [2.0, 0.0, 1.0], [0.0, 3.0, 1.0]])
    points = np.array([[0, 0, 0], [1, 1, 0], [1, 1, 2], [2, 1, 2]])
    brute = np.stack([votes @ y[np.arange(3), x] for x in points], axis=1)
    q, j = peak(votes, steps, y)
    assert q[0, 0] == 2
    assert np.array_equal(q, brute.max(axis=1))
    assert np.array_equal(j, brute.argmax(axis=1))
    q, j = peak(votes, steps[:0], y)
    assert np.all(j == 0) and np.array_equal(q, brute[:, 0])


def test_hull_matches_linear_program_including_free_and_overbudget():
    rng = np.random.default_rng(8149)
    for r in [0.0, 0.04, 0.5, 1.0]:
        cheap = rng.random((8, 5, 2))
        lex = cheap[:, 0]
        best = cheap.max(axis=1)
        final = rng.random((8, 2))
        budget = np.array([0.0, 0.02, 0.08, 0.2, 0.39, 0.86, 1.0, 1.7])
        result = hull(lex, best, final, budget, r)
        for i, b in enumerate(budget):
            for m in range(2):
                score = np.r_[lex[i, m], cheap[i, :, m], final[i, m]]
                lp = linprog(
                    -score, A_ub=[np.r_[0.0, [r] * 5, 1.0]], b_ub=[b], A_eq=[np.ones(7)], b_eq=[1.0]
                )
                assert lp.success and abs(lp.fun + result[i, m]) < 1e-8


def test_required_is_lower_bound_for_joint_rival():
    x = np.array([[0.9, 0.45], [0.8, 0.7], [0.9, 0.8], [0.98, 0.97]])
    y = np.array([[0.9, 0.65], [0.6, 0.7], [0.8, 0.7], [0.99, 0.99]])
    assert np.allclose(required(x, y, 0), [1.0, 0.0, 0.0, 1.0])
    assert np.allclose(required(x, y, 0.01), [0.95, 0.0, 0.0, 0.5])
    assert np.allclose(required(x, y, 0.25), 0)


def test_duplicate_questions_are_resampled_as_a_unit():
    ids = np.array(["repeat", "distinct", "repeat", "other"])
    block = np.vstack(list(weights(ids, 28, reps=100, block=9)))
    assert np.array_equal(block, np.vstack(list(weights(ids, 28, reps=100, block=7))))
    assert np.all(block[:, 0] == block[:, 2]) and np.all(block[:, [0, 1, 3]].sum(1) == 3)
    assert block.shape == (101, 4) and np.all(block[0] == 1)
    assert np.ptp(block[1:].sum(1)) > 0


def test_joint_frequency_uses_paired_trials_and_hard_guard():
    n = REPS + 1
    ref = np.full((n, 2), 0.9)
    arm = ref.copy()
    hard = ref.copy()
    arm[0, 1] = 0.89
    arm[1, 0] = 0.88
    hard[2, 1] = 0.88
    price = np.full(n, 0.4)
    price[3] = 0.401
    positive = np.ones(n, dtype=bool)
    positive[4] = False
    free, guard = margin_stats(
        {}, 0.01, price, arm, ref, hard, ref, np.full(n, 0.8), np.full(n, 0.75), positive
    )
    assert free["ratio"] == 2 and free["passes"] == 1 and free["joint_draws"] == REPS - 3
    assert guard["quality_draws"] == REPS - 2 and guard["joint_draws"] == REPS - 4
