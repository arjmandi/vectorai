import numpy as np
from recalibrate import discriminant, pair_diagnostic, ridge


def test_conditional_frequencies():
    rng = np.random.default_rng(413)
    x = rng.normal(size=(123, 6))
    y = rng.choice([2, 4, 6], size=123)
    head = ridge(x, y, 8)
    z = x - x.mean(axis=0)
    gram = z.T @ z
    penalty = np.eye(6) * (0.002 * np.trace(gram) / 6 + 1e-14)
    direct = np.linalg.solve(gram + penalty, z.T @ np.eye(8)[y])
    a = z @ direct + np.eye(8)[y].mean(axis=0)
    pred = x @ head[:-1] + head[-1]
    np.testing.assert_allclose(pred[:, [2, 4, 6]], a[:, [2, 4, 6]], atol=1e-7)
    assert np.all(head[-1, [0, 1, 3, 5, 7]] == -1e8)
    assert discriminant(x, y, 8).shape == head.shape


def test_pair_margin():
    y = np.random.default_rng(414).normal(size=(127, 4))
    assert pair_diagnostic(y, y)["paired_pct"] == 100
    assert pair_diagnostic(np.zeros_like(y), y)["paired_pct"] == 50
    assert pair_diagnostic(-y, y)["paired_pct"] == 0
    assert pair_diagnostic(y, y)["single_pct"] == 100
