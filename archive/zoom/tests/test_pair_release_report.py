import numpy as np

from src.pair_release import PRIMARY
from src.pair_release_report import paired, select


def test_paired_works_on_repeated_text():
    x = np.array([[0, 1, 1], [1, 1, 1], [1, 1, 1]], float)
    v = paired(x, [0, 1, 1], 12, 3000)
    assert np.allclose(v[0], x.mean(0))
    assert np.allclose(v[:, 1:], 1)
    assert set(v[:, 0]) == {0, 2 / 3, 1}
    assert np.array_equal(v, paired(x, [0, 1, 1], 12, 3000))
    assert np.array_equal(v, paired(x[[1, 0, 2]], [3, 8, 3], 12, 3000))


def test_reselect_on_both_metrics():
    p = {
        "beam2": np.array([[12, 0.80, 0.85]] * 4),
        PRIMARY: np.array([[5, 0.80, 0.85], [4, 0.81, 0.82], [4, 0.79, 0.86], [4, 0.80, 0.84]]),
        "small": np.array([[4, 0.80, 0.85], [6, 0.80, 0.85], [3, 0.78, 0.85], [1, 0.85, 0.82]]),
    }
    names, r, ok, eligible = select(p, 0)
    assert list(names) == ["small", "small", "beam2", "beam2"]
    assert np.allclose(r, [0.8, 1.5, 3, 3])
    assert ok.tolist() == [True, False, False, False]
    assert eligible["small"].tolist() == [True, True, False, False]
    assert select(p, 0.01)[2].tolist() == [True, False, True, True]
    assert select(p, 0.04)[2].all()
