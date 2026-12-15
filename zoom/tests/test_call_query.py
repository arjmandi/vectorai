from itertools import product

import numpy as np
import pytest

from src.call_query import Call, allocate, features, replay


@pytest.mark.parametrize(
    "n,batch,r",
    list(product((1, 9, 65, 128, 160, 1953), (1, 32, 128), (0.0, 0.25, 0.5, 0.75, 0.9, 1.0))),
)
def test_schedule(n, batch, r):
    a = np.random.default_rng(n).integers(0, 4, n).astype(float)
    expected = []
    for i in range(0, n, batch):
        x = a[i : i + batch]
        k = int(r * len(x) + 0.5)
        priority = sorted(range(len(x)), key=lambda j: -x[j])
        expected.extend([j in priority[:k] for j in range(len(x))])
    np.testing.assert_array_equal(replay(a, r, batch), expected)
    use = allocate(a, r)
    assert use.sum() == int(n * r + 0.5)
    if 0 < use.sum() < n:
        assert a[use].min() >= a[~use].max()


def test_ex_ante():
    qs = ["Red or green?", "What was André doing upstairs later?"]
    p = np.array([[0.25, 0.25, 0.25, 0.25], [0.5, 0.4, 0.1, 0.0]])
    c = np.array([[0.25, 0.25, 0.25, 0.25], [0.1, 0.1, 0.2, 0.6]])
    s = np.array([4, 8, 2, 7])
    x = features(qs, p, c, s)
    np.testing.assert_allclose(x[:, 2], [2.5, 3.3])
    np.testing.assert_allclose(x[:, 9], [4, 2])
    np.testing.assert_allclose(features(qs[:1], p[:1], c[:1], s), x[:1])
    model = Call(x.mean(0), np.maximum(1, x.std(0)), np.ones(x.shape[1]), None)
    np.testing.assert_allclose(model.score(x, "low_entropy"), -x[:, 1])
    np.testing.assert_allclose(model.score(x, "support"), x[:, 2])
    np.testing.assert_allclose(model.score(x, "low_length"), -x[:, 0])
    np.testing.assert_allclose(model.score(x, "linear").sum(), 0, atol=1e-12)
    with pytest.raises(ValueError):
        model.score(x, "future")
    with pytest.raises(ValueError):
        features(qs, p, c * 2, s)
    with pytest.raises(ValueError):
        features(qs, p[:, :3], c, s[:3])
    for a, r in (([1, np.nan], 0.5), ([], 0.0), ([2, 4], 1.2), ([2, 3], -0.1)):
        with pytest.raises(ValueError):
            allocate(a, r)
