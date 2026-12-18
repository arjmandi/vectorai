import numpy as np

from src.dill_report import paired_extremes


def test_reselect_on_each_whole_book_draw():
    rng = np.random.default_rng(42)
    a = rng.random((8, 45, 3, 2))
    w = rng.integers(0, 3, size=(17, 8))
    groups = {str(i): rng.random(45) < 0.6 for i in range(7)}
    result = paired_extremes(a, w, groups, block=3)
    for key, mask in groups.items():
        raw = np.einsum("ab,bcde->acde", w, a[:, mask])
        np.testing.assert_allclose(result[key][:, :3], raw.max(axis=1))
        np.testing.assert_allclose(result[key][:, 3], raw.mean(2).max(axis=1))
