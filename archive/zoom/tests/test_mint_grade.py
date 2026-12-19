import numpy as np

from src.mint_grade import (
    ORIGINAL,
    SIZE,
    by_article,
    choose,
    controls,
    fixed_index,
    index,
    selected_actions,
)
from src.mint_rules import NAMESP, PATHS, RULES, SCOPE, N
from src.mint_stats import describe


def test_new_catalog_complete():
    assert fixed_index(ORIGINAL) == (0, 1, 0) and fixed_index(SIZE - 1) == (3, 8, N - 1)
    assert describe(0)["depth"] == 0 and describe(ORIGINAL)["depth"] == 1
    assert describe(SIZE - 1)["entry"] == N - 1
    assert len(set(controls().values())) == len(controls())


def test_each_reply_is_charged_at_the_right_article_and_depth():
    g = np.random.default_rng(180421)
    n = 27
    d = g.integers(0, 9, size=(8, 156, n), dtype="u1")
    d[:, 3:30] = d[:, :1]
    d[:, 30:40] = d[:, 1:2]
    d[:, 40:45] = d[:, 2:3]
    menu = g.normal(size=(n, 9, 6))
    cluster = g.permutation(np.arange(n) % 5)
    levels = g.integers(0, 9, size=n)
    levels[:3] = [0, 8, 2]
    rows = selected_actions(d, levels)
    arr, count = by_article(rows, menu, cluster)
    assert count == len({tuple(x) for x in rows})
    full = np.zeros_like(arr)
    for i, c in enumerate(cluster):
        for j in range(len(rows)):
            action = d[levels[i] - 1, j, i] if levels[i] else 8
            full[j, c] += menu[i, action]
    np.testing.assert_allclose(full, arr, atol=1e-14)


def test_primary_one_point_then_f1_then_enumeration():
    q = np.zeros((len(PATHS), N, 4))
    q[:, 52] = [0.998, 0.95, 0.95, 0.5]
    q[:, 184] = [0.82, 0.795, 0.795, 0.80]
    q[2, 187] = [0.87, 0.795, 0.80, 0.795]
    q[2, 188] = q[2, 187]
    lim = np.array([[80, 24, 7], [20, 5, 3]])
    result = choose(lim, q * np.array([100, 100, 29, 10]), np.full(4, 0.80))
    assert result["overall_48"] == (index(2, 187), 48)
    assert result["overall_55"] == (index(2, 187), 55)
    for a, name in enumerate(NAMESP):
        assert result["fit_" + name][0] // N == a
        for scope in SCOPE:
            idx, b = result["fit_" + name + "_" + scope]
            assert b == 48 and RULES[idx % N][3] == scope
