from itertools import product

import numpy as np
import pytest

from src.stable_pair import percentile, profile, samples


@pytest.mark.parametrize("k", range(1, 6))
def test_weights(k):
    a, b = samples(k)
    x = np.arange(len(b)) ** 1.5
    for q in (0, 0.01, 0.025, 0.5, 0.975, 0.99, 1):
        assert np.isclose(percentile(x, b, q), np.quantile(np.repeat(x, b), q))
    base = np.arange(1, 2 * k + 1)
    test = np.sqrt(base)
    stats = profile(base, test, a, b)
    which = np.array(list(product(range(2), repeat=2 * k))) + 2 * (np.arange(2 * k) // 2)
    ratios = base[which].sum(axis=1) / test[which].sum(axis=1)
    assert np.isclose(stats["lo"], np.quantile(ratios, 0.025))
    assert np.isclose(stats["hi"], np.quantile(ratios, 0.975))


def test_rejections():
    with pytest.raises(ValueError):
        samples(10)
    with pytest.raises(ValueError):
        profile(np.zeros(4), np.zeros(4), *samples(2))
