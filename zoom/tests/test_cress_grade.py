from types import SimpleNamespace

import numpy as np

from experiments.cress_grade import inherited
from src.cress_finish import BILL, menu
from src.cress_grade import OLD, Grades, choose, flags


def test_inherited_dedup_at_all_three_levels():
    q = SimpleNamespace(
        index=np.array([[0, 0, 0], [1, 1, 1], [0, 2, 2]]),
        groups=np.array([0, 2, 0, 1, 1, 0, 3, 1]),
        inputs=np.array([10, 20, 30, 40]),
        starts=np.array([0, 2, 5]),
    )
    a = SimpleNamespace(measurements=np.array([2, 4, 2, 3, 3, 2, 5, 3])[:, None])
    result = inherited(q, a)
    np.testing.assert_array_equal(result[:, 3:], [[1, 10, 2], [3, 90, 12], [2, 30, 5]])


def test_selection_limit_uses_per_plan_prices_and_joint_worst_case():
    m = menu()
    info = flags()
    prices = np.zeros((1, 3, len(m.plans) + OLD, len(BILL)), int)
    prices[..., 3] = 480 * 3
    x = np.zeros((1, 3, len(m.choices) + OLD, 3, 2))
    a, b, c = np.flatnonzero(info["primary"])[:3]
    x[:, :, a] = 350
    x[:, :, b] = 380
    x[:, :, b, 1, 1] = 0
    x[:, :, c] = 400
    prices[:, :, info["owner"][c], 3] = 480 * 8 + 1
    x[:, :, -1] = 380
    g = Grades(np.array([1]), (), np.array([[480, 240, 240]]), x, prices, None, None)
    v = choose(g)
    assert v[0]["index"] == a and v[1]["index"] == b and np.isclose(v[0]["worst"], -6.25)
    assert v[0]["policies"] == 34
    assert len(v) == 7
    assert np.array_equal(g.group("few")[0], [240])
