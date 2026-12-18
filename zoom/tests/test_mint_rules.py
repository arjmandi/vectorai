import numpy as np

from src.mint_rules import N, Panel, posteriors, rank


def test_single_response_belief_and_untouched_columns():
    p = np.array([[0.4, 0.4, 0.2]])
    q = np.array([[[0.8, 0.5, 0.5]], [[0.25, 0.25, 0.25]]])
    seen = np.array([[True, False, False]])
    z = posteriors(p, q, seen)
    prob = z / z.sum(2, keepdims=True)
    np.testing.assert_allclose(prob[[3, 6], 0, 0], [0.8, 0.25])
    np.testing.assert_array_equal(z[:, 0, 1:], np.tile(p[0, 1:], (len(z), 1)))


def test_ties_and_availability():
    x = np.array([[[4.0, 4.0, 5.0], [3.0, 5.0, 4.0]], [[4.0, 4.1, 3.0], [9.0, 5.0, 5.0]]])
    possible = np.array([[True, True, False], [False, True, True]])
    old = np.array([0, 2])
    np.testing.assert_array_equal(rank(x, possible, old, 1.0), [[0, 1], [1, 2]])
    np.testing.assert_array_equal(rank(x, possible, old, 1.1), [[0, 1], [0, 2]])


def test_held_out_cells_do_not_vote():
    rng = np.random.default_rng(77)
    n = 21
    seen = rng.random((n, 8)) > 0.5
    seen[:, 2] = True
    eligible = np.column_stack([seen, np.ones(n, bool)])
    prior = rng.dirichlet(np.ones(9), n)[:, :8]
    panel = Panel(
        prior.argmax(1),
        seen,
        eligible,
        np.full(n, 2),
        prior,
        rng.random((2, n, 8)),
        rng.random((n, 9, 9)),
        rng.random((n, 8, 6)),
        rng.random(n),
        rng.integers(1, 12, (4, n, 8)),
    )
    y = panel.decide()
    assert y.shape == (N, n)
    np.testing.assert_array_equal(y, panel.decide(True))
    assert np.all(eligible[np.arange(n), y])
