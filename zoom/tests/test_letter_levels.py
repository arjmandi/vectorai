import numpy as np
import pytest

from src.letter_levels import Layout
from src.runs import compile_runs

pytest.importorskip("pybind11")


@pytest.mark.parametrize("seed", range(16))
def test_literal_cost_and_upper_bound(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(2, 38, (13, 10))
    p = rng.random((*x.shape, 15))
    p /= p.sum((1, 2), keepdims=True)
    words = rng.integers(1, 7, 40) if seed % 2 else None
    caps = [2, 6, 12, 17, 26]
    layout = Layout.from_windows(x, p)
    level, _ = layout.fit(words)
    assert layout.verify(level, words)[:, 1].max() < 1.0e-10
    v = layout.marginal(words, fraction=True) * layout.costs(words)
    np.testing.assert_allclose(np.add.reduceat(v, layout.ptr[:-1]), 1.0)
    _, value, used, _ = compile_runs(x, [0, 40], p, caps, words)
    prev = np.zeros(len(level), bool)
    conf = rng.uniform(0.25, 1, len(x))
    for j, (picked, high) in enumerate(layout.single(level, caps, words)):
        assert np.all(prev <= picked)
        assert np.all(layout.attained(picked) <= value[:, j] + 1.0e-10)
        assert np.all(value[:, j] <= high + 1.0e-10)
        matrix = layout.matrix(picked)
        price = ((matrix >= 0) * (words[matrix] if words is not None else 1)).sum(1)
        assert np.all(price <= caps[j]) and np.all(used[:, j] <= caps[j])
        prev = picked
    prev[:] = False
    for j, (picked, high) in enumerate(layout.pooled(level, caps, words, conf)):
        assert np.all(prev <= picked)
        assert conf @ layout.attained(picked) <= high + 1.0e-10
        assert conf @ value[:, j] <= high + 1.0e-10
        assert layout.costs(words)[picked].sum() <= len(x) * caps[j]
        prev = picked
