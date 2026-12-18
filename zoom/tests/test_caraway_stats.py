import numpy as np

from src.caraway_stats import CONTROL, anonymize, ci, cluster_boot


def test_clustered_unequal_and_controls():
    labels = ["a", "b", "a", "a"]
    hits = np.zeros((4, len(CONTROL), 2, 4), int)
    hits[:, 0] = np.array([1, 0, 1, 1])[:, None, None]
    hits[:, 1] = 1 - hits[:, 0]
    result = anonymize(labels, hits, np.ones((4, 3), int))
    assert result[:, 0].tolist() == [1, 3]
    draws = cluster_boot(result[:, 3:], result[:, 0], draws=500)
    assert set(draws[:, 0]) == {0, 0.75, 1}
    assert np.allclose(draws[:, 0] + draws[:, 8], 1)
    assert draws.max(1).min() == 0.75
    assert ci(draws[:, 0], 8)["sim_lo"] == 0
