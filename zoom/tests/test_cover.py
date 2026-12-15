import os
import shutil
from itertools import combinations

import numpy as np
import pytest

from src.coverage import choose, evaluate

pytest.importorskip("pybind11")
pytestmark = pytest.mark.skipif(
    not shutil.which(os.environ.get("CXX", "c++")), reason="Needs C++ compiler"
)


@pytest.mark.parametrize("length", [8, 10, 14])
def test_interval_reference(length):
    rng = np.random.default_rng(16 + length)
    x = np.arange(length)[None].repeat(5, axis=0)
    rng.shuffle(x.T)
    v = rng.integers(0, 20, size=(*x.shape, 15)).astype(float)
    v[0] = 0
    v[1, :, 2:] = 0
    for name in ("bounded", "all", "individual", "greedy", "spaced", "keep"):
        a, b, c = choose(x, length, v, [1, 2, 3], mode=name)
        for i, row in enumerate(x):
            old = set()
            for step in range(3):
                k = step + 1
                loc = a[i, step, :k]
                assert len(set(loc)) == len(loc)
                value = evaluate(row, length, v[i], loc)
                assert np.isclose(value, b[i, step])
                if name in ("all", "bounded", "keep"):
                    ref = max(
                        evaluate(row, length, v[i], np.array(ids))
                        for ids in combinations(range(2, length - 2), k)
                        if (name != "keep" or set(ids) >= old)
                    )
                    assert np.isclose(value, ref)
                if name == "keep":
                    assert set(loc) >= old
                old = set(loc)


def test_compress_intervals():
    rng = np.random.default_rng(121)
    x = np.array(
        [[7, 9, 10, 30, 12000, 7432018, 57, 90, 105, 1599, 10981, 75, 231, 123, 131, 12]] * 32
    )
    n = 8000000
    v = rng.random((*x.shape, 15))
    counts = (1, 3, 5, 8)
    a, z, r = choose(x, n, v, counts, "all")
    b, y, s = choose(x, n, v, counts, "bounded")
    np.testing.assert_allclose(z, y)
    assert (r > s).any()
    for i in range(len(x)):
        for t, k in enumerate(counts):
            assert y[i, t] == pytest.approx(evaluate(x[i], n, v[i], b[i, t, :k]))


def test_bad_inputs():
    z = np.ones((1, 2, 15))
    with pytest.raises(ValueError):
        choose([[0, 1]], 2, z, [1])
    with pytest.raises(ValueError):
        choose([[0, 1]], 8, -z, [1])
    with pytest.raises(ValueError):
        choose([[0, 1]], 8, z, [80])
    with pytest.raises(ValueError):
        choose([[0, 1]], 8, z, [2, 1])
