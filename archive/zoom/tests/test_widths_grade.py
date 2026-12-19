import numpy as np
import pytest

from experiments.widths_grade import PAIRS, SCORES, SEED, contrasts


def test_strata():
    names = sorted({k for a, b, _ in PAIRS for k in (a, b)})
    rng = np.random.default_rng(411)
    data = {k: rng.uniform(0.25, 2, (8, len(SCORES) + 1)) for k in names}
    rows = contrasts(data, [3, 5], 113)
    gen = np.random.default_rng(SEED)
    samples = np.hstack((gen.integers(3, size=(113, 3)), 3 + gen.integers(5, size=(113, 5))))

    def get(row, arm):
        a = data[row[arm]][samples].mean(axis=1)
        if row["metric"] == "error":
            return np.sqrt(a[:, 0] / a[:, 1])
        return a[:, SCORES.index(row["metric"]) + 1]

    assert len(rows) == 8
    for row in rows:
        bound = np.quantile(get(row, "method") - get(row, "control"), [0.025 / 8, 1 - 0.025 / 8])
        np.testing.assert_allclose(bound, [row["lower"], row["upper"]])
    for shape in ([7], [8, 1], [-1, 9]):
        with pytest.raises(ValueError):
            contrasts(data, shape, 50)
    equal = {k: data["field"] for k in names}
    assert all(r["lower"] == r["upper"] == r["delta"] == 0 for r in contrasts(equal, [8], 150))
