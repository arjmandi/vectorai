from itertools import product

import numpy as np
import pytest

from src.response_oracle import attainable, route_panel


def test_independent_question_assignment():
    rng = np.random.default_rng(9074)
    for _ in range(10):
        y = rng.integers(2, size=(5, 3))
        base = rng.integers(2, size=5)
        score = attainable(y, base)
        exact = max(
            sum(y[i, j] for i, j in enumerate(solution)) for solution in product(range(3), repeat=5)
        )
        assert score["possible"] == exact
        assert score["both"] + score["only_reference"] == int(base.sum())
        assert score["both"] + score["only_menu"] == exact
        assert score["extra"] == exact - int(y.sum(axis=0).max())


def test_each_new_view_can_have_a_different_oracle():
    y = np.zeros((4, 3, 2), dtype=bool)
    y[:, 2, :] = True
    y[:2, 0, 0] = True
    y[1:, 1, 1] = True
    out = list(
        route_panel(y, {"allowed": [0, 1]}, 2, [("all", np.ones(4, bool))], "views", ["a", "b"])
    )
    assert [r["possible"] for r in out] == [2, 3]
    assert [r["reference"] for r in out] == [4, 4]
    with pytest.raises(ValueError):
        attainable(np.full((4, 2), 0.5), np.ones(4))
