from itertools import combinations

import numpy as np
import pytest

from src.jury_choose import matrices, run
from src.surplus import CUTS, OPTIONS
from src.surplus_run import Reply, fixed, route, validate


def test_all_opening_rules_have_only_paid_inputs():
    n = OPTIONS
    view = np.arange(n)
    scores = np.broadcast_to([0.1, 0.4, 0.7], (n, 3))
    h = np.broadcast_to(0.004, n)
    z = np.zeros((n, OPTIONS, 2))
    z[view, view, 0] = 1
    z[:, 0, :] = 0
    z[:, 1:, 1] = 1.0
    requested = []

    def read(step, i):
        requested.append(i)
        if step == 0:
            return Reply(scores[i, step], lines=z[i])
        if step == 1:
            return Reply(scores[i, step], threshold=h[i])
        return Reply(scores[i, step])

    display, ids = route(n, "option", 0.01, read)
    assert np.array_equal(ids, view)
    validate(display[:, None, :])
    assert np.array_equal(requested[0], view)
    assert np.array_equal(requested[1], view[2:])
    assert np.array_equal(requested[2], np.r_[1, 3, 4 + np.flatnonzero(0.004 > CUTS)])
    for step, paid in enumerate(requested):
        assert np.all(display[paid, step] == step)


@pytest.mark.parametrize("seed", range(6))
def test_constant_prefix_matches_old_choices(seed):
    g = np.random.default_rng(seed)
    n, m = 2, 4
    i, j = np.array(list(combinations(range(m), 2))).T
    aux = g.uniform(size=(n, len(i), 3))
    # Keep every directed distance above half the diameter, as required by the old solver.
    aux[:, :, 1:] = 0.55 + 0.45 * aux[:, :, 1:]
    raw = matrices(
        g.random((n, m)) < 0.2,
        g.random((n, m)),
        i,
        j,
        aux,
        g.random((n, len(i), 2)),
        g.random((n, len(i))) - 0.5,
    )
    order = np.array([[0, 1, 2, 3], [1, 0, 2, 3], [2, 1, 3, 0]])
    for mask in [7, 10, 15]:
        d = fixed(raw, order, mask)
        idx = np.flatnonzero((mask >> np.arange(4)) & 1)
        chosen, _ = run(raw, ~raw["empty"], order[:, idx])
        for method, display in d.items():
            validate(display)
            pos = np.take_along_axis(np.broadcast_to(order, display.shape), display[:, :, idx], 2)
            np.testing.assert_array_equal(pos, chosen[method])


def test_lone_and_invalid():
    x = np.array([[[0, -1, 0], [0, 1, -1]]])
    assert validate(x).sum() == 4
    for v in [np.array([[[0, -1, 1]]]), np.array([[[2, 1, 0]]]), np.full((2, 1, 3), -1)]:
        with pytest.raises(ValueError):
            validate(v)
