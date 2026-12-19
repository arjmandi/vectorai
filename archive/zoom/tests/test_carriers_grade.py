import numpy as np
import pytest

from experiments.carriers_grade import PAIRS, SCORES, SEED, paired


def matrix():
    rng = np.random.default_rng(59)
    groups = sorted({k for a, b, _ in PAIRS for k in (a, b)})
    return {k: rng.uniform(0.25, 2, (7, len(SCORES) + 1)) for k in groups}


def test_nonlinear_difference():
    vals = matrix()
    arms = paired(vals, [3, 4], 177)
    assert len(arms) == 9
    rng = np.random.default_rng(SEED)
    subset = np.hstack((rng.integers(3, size=(177, 3)), 3 + rng.integers(4, size=(177, 4))))
    for row in arms:

        def score(key, which, row=row):
            avg = vals[key][which].mean(axis=-2)
            if row["metric"] == "error":
                return np.sqrt(avg[..., 0] / avg[..., 1])
            return avg[..., SCORES.index(row["metric"]) + 1]

        a, b = row["method"], row["control"]
        assert row["delta"] == pytest.approx(score(a, slice(None)) - score(b, slice(None)))
        expected = np.quantile(score(a, subset) - score(b, subset), [0.025 / 9, 1 - 0.025 / 9])
        np.testing.assert_allclose([row["lower"], row["upper"]], expected)


@pytest.mark.parametrize("sizes", [[], [0, 7], [1, 1], [9], [3, -1, 5]])
def test_wrong_shape(sizes):
    with pytest.raises(ValueError):
        paired(matrix(), sizes, 15)


def test_ties():
    x = matrix()
    y = {k: x["field"] for k in x}
    assert all(r["lower"] == r["upper"] == r["delta"] == 0 for r in paired(y, [3, 4], 250))
