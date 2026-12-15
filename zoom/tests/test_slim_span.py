"""Independent brute-force comparison and masking for small reader calls."""

import numpy as np
import pytest
from scipy.special import logsumexp

from src.slim_span import pack, summarize


@pytest.mark.parametrize("seed", range(24))
def test_best_span(seed):
    rng = np.random.default_rng(seed)
    q = [rng.integers(103, 1200, size=i + 2) for i in range(5)]
    d = [rng.integers(103, 1500, size=j) for j in [1, 3, 44, 65, 901]]
    ids, types, at, n = pack(q, d, 48)
    assert ids.shape == (5, 48)
    z = rng.normal(size=ids.shape + (2,)).astype("f")
    for i in range(5):
        view = np.r_[101, q[i], 102, d[i][: n[i]], 102]
        assert np.array_equal(ids[i, : len(view)], view)
        assert not ids[i, len(view) :].any()
        assert np.array_equal(types[i], (np.arange(48) >= at[i]) & (np.arange(48) < len(view)))
        z[i, 1 : at[i]] = 1e5
        z[i, at[i] + n[i] :] = -1e5
    x = summarize(z, at, n)
    for i in range(len(x)):
        y = z[i, at[i] : at[i] + n[i]]
        choices = [
            (y[a, 0] + y[b, 1], a, b + 1)
            for a in range(len(y))
            for b in range(a, min(a + 30, len(y)))
        ]
        choices.sort(key=lambda t: -t[0])
        peak, a, b = choices[0]
        assert list(x[i, :2]) == [a, b]
        assert np.isclose(x[i, 2], peak)
        assert np.isclose(x[i, 3], z[i, 0].sum())
        assert np.isclose(x[i, 4], peak - (-100 if len(choices) == 1 else choices[1][0]))
        assert np.isclose(x[i, -1], peak - logsumexp(np.vstack((z[i, 0], y)), 0).sum(), atol=2e-6)
        assert x[i, -2] == len(y)


def test_ties_padding_and_invalid():
    scores = np.zeros((2, 61, 2))
    scores[:, 1:4] = np.nan
    assert (summarize(scores, [4, 4], [33, 57])[:, :2] == [0, 1]).all()
    with pytest.raises(ValueError):
        summarize(scores, [3, 3], [34, 58])
    with pytest.raises(ValueError):
        summarize(scores, [4, 4], [34, 58])
    with pytest.raises(ValueError):
        pack([[1]], [[2]], 4)
    with pytest.raises(ValueError):
        pack([[1]], [[]])
