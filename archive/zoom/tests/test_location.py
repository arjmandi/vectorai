import numpy as np
import pytest

from experiments.common import hull
from experiments.location import WIDTHS, all_widths, frontier
from src.windows import Windows


@pytest.mark.parametrize("seed", range(16))
def test_best_width(seed):
    rng = np.random.default_rng(seed)
    n = 2 + 25 * seed
    score = rng.normal(size=(n, 3)) * 2
    law = Windows.posterior(score, temp=1.7)
    positions, pred = all_widths(law)
    for k in rng.permutation(len(WIDTHS))[:30]:
        expected = law.best(WIDTHS[k])
        assert positions[k] == expected.start
        assert pred[k] == pytest.approx(expected.covered)


@pytest.mark.parametrize("seed", range(16))
def test_true_static_hull(seed):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.integers(10, 30, 18))
    y = rng.random(len(x))
    for target in np.linspace(x.min(), x.max(), 30):
        z, a, b, p, order = frontier(x, y, target)
        assert np.all(np.diff(x[order]) > 0)
        assert np.all(np.diff(y[order]) > 0)
        assert z == pytest.approx(hull(x, y, target)[0])
        assert x[a] * p + x[b] * (1 - p) <= target + 1.0e-9
