import numpy as np

from src.marigold_report import Panel, combine, extreme


def test_missing_metric_and_global_vs_coordinatewise_maxima():
    z = np.random.default_rng(42)
    a = z.random((60, 15, 3, 2))
    b = z.random((60, 21, 3, 1))
    w = np.vstack([np.ones(60), z.integers(0, 3, size=(15, 60))])
    first = Panel(list("abcdefghijklmno"), a, (0, 1))
    second = Panel(list("abcdefghijklmnopqrstu"), b, (2,))
    keep = {"up": np.arange(15) % 2 == 0, "left": np.arange(15) < 8}
    x = extreme(w, first, keep, chunk=2)
    y = extreme(w, second, {"all": np.ones(21, bool)}, chunk=3)["all"]
    for k, g in keep.items():
        joint = combine(x[k], y)
        assert np.array_equal(joint.sizes, [8, 8, 21])
        exact = np.einsum("ab,bcde->acde", w, a[:, g])
        np.testing.assert_allclose(joint.scores[:, :3, :2], exact.max(1))
        np.testing.assert_allclose(joint.scores[:, 3, :2], exact.mean(2).max(1))
        assert np.all(joint.approx()[:, 3] >= joint.approx()[:, 4] - 1e-12)
