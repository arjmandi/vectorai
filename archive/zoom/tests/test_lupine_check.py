import numpy as np

from src.lupine_check import upper


def test_tight_box_quadratic_nonzero_slope_at_minimum():
    rng = np.random.default_rng(42)
    for _ in range(100):
        z = rng.uniform(-4, 4, 8)
        box = rng.random(8)
        x = rng.uniform(-1, 1, 8) * box
        sol = np.clip(z, -box, box)
        value, step = upper(x, x - z, box)
        expected = ((x - z) @ (x - z) - (sol - z) @ (sol - z)) / 2
        assert abs(value - expected) < 1e-13
        assert np.isclose(step, np.max(np.abs(x - sol)))
        assert upper(sol, sol - z, box) == (0.0, 0.0)
