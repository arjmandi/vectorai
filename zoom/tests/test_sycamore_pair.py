import numpy as np

from src.azalea_compare import maxima, weights
from src.sycamore_pair import distinct


def test_all_paired_maxima_without_counting_same_trace_twice():
    r = np.random.default_rng(16)
    a = r.integers(0, 31, (7, 10, 3))
    x = np.concatenate([a, a[:, [5, 3, 7]], a], axis=1)
    y = x[:, distinct(x)]
    assert np.array_equal(y, a)
    w = weights(7, 2200)
    assert np.array_equal(maxima(w, x), maxima(w, y))
    # A different per-book arrangement must remain even when totals agree.
    x = np.concatenate([x, a[::-1, :1, :]], axis=1)
    assert len(distinct(x)) == 11
