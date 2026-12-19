import numpy as np

from experiments.common import bootstrap, hull


def test_cluster_bootstrap_keeps_unequal_cluster_sizes_after_chunking():
    groups = np.repeat(np.arange(2050), 1 + np.arange(2050) % 4)
    sample = np.cos(np.arange(len(groups)) * 0.13)
    ids = np.random.default_rng(42).integers(2050, size=(500, 2050))
    expected = np.bincount(groups, weights=sample)[ids].sum(1) / np.bincount(groups)[ids].sum(1)
    assert bootstrap(sample, groups, n=500, seed=42) == [
        sample.mean(),
        *np.quantile(expected, [0.025, 0.975]),
    ]


def test_hull_skips_ineffective_intermediate_option_and_can_leave_slack():
    cost = [1, 2, 4, 5]
    score = [0.5, 0.52, 0.8, 0.55]
    val, i, j, weight = hull(cost, score, 2.5)
    assert np.isclose(val, 0.65)
    assert {i, j} == {0, 2}
    assert np.isclose(weight, 0.5)
    assert np.isclose(hull(cost, score, 5)[0], 0.8)
