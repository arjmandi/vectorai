import numpy as np

from experiments.attribution_precision import normal
from experiments.inversion import fit


def test_stable_objective_includes_constant_columns():
    rng = np.random.default_rng(8648)
    x = rng.normal(size=(3278, 12)).astype("f")
    x[:, :2] = [0.14285715, -0.14285715]
    y = rng.normal(0, 0.15, (len(x), 7)).astype("f")
    lo, target, _ = normal(x, y, "f")
    np.testing.assert_array_equal(np.linalg.solve(lo, target), fit(x, y))
    hi, rhs, lam = normal(x, y, "d")
    a = np.column_stack([x, np.ones(len(x))])
    np.testing.assert_allclose(hi, a.T @ a + lam * np.eye(a.shape[1]), atol=1e-10)
    np.testing.assert_allclose(rhs, a.T @ y, atol=1e-10)
    assert np.linalg.eigvalsh(hi)[0] >= lam - 1e-9
    ref = np.linalg.lstsq(
        np.vstack([a, np.sqrt(lam) * np.eye(a.shape[1])]),
        np.vstack([y, np.zeros_like(rhs)]),
        rcond=None,
    )[0]
    np.testing.assert_allclose(ref, np.linalg.solve(hi, rhs), atol=1e-10)
