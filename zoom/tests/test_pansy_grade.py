import numpy as np

from src.pansy_grade import calibration, choose, controls, losses
from src.pansy_rules import CAT, NAMES, PRIMARY, SIZE, TOTAL, old


def test_forecast_loss_is_finite_and_rewards_calibration():
    p = np.array([0.0, 0.3, 0.6, 1.0])
    y = p.copy()
    for k, item in losses(p, y).items():
        assert np.isfinite(item).all() and (item < losses(1 - p, y)[k]).all()


def test_calibration_keeps_right_corner_and_weights_articles():
    rng = np.random.default_rng(216)
    n = 64
    g = np.arange(n) % 5
    use = np.arange(n) % 4 != 0
    data = rng.random((3, n))
    p = rng.random((3, len(NAMES), n))
    p[:, 5] = data
    w = np.vstack([np.ones(5, dtype=int), rng.multinomial(5, np.full(5, 0.2), size=200)])
    rows, summary = calibration("test", p, (data, use, g), w)
    assert summary["right"].sum() == 48 and summary["losses"].shape == (12, len(NAMES), 5)
    (rec,) = [
        r
        for r in rows
        if r["mode"] == "solve"
        and r["model"] == NAMES[5]
        and r["against"] == "raw"
        and r["metric"] == "squared"
        and r["scope"] == "local"
    ]
    assert rec["error"] == 0 and rec["lo"] > 0
    np.testing.assert_allclose(rec["reduction"], np.mean((p[0, 0, use] - data[0, use]) ** 2))


def test_tuning_keeps_hard_cases():
    lim = np.array([[80, 13, 7], [20, 7, 3]])
    q = np.zeros((TOTAL, 4))
    q[5] = [0.99, 0.99, 0.99, 0.75]
    q[6] = [0.91, 0.92, 0.89, 0.795]
    j = next(i for i, t in enumerate(CAT) if t[3] == "words")
    q[j] = [0.85, 0.88, 0.86, 0.81]
    record = choose(lim, q * np.array([100, 100, 20, 10]), np.full(4, 0.80))
    assert record["strict_overall_1664"] == (j, 1664)
    assert record["tolerant_overall_1535"] == (6, 1535)
    assert record["strict_conventional_1535"] == (j, 1535)
    assert record["primary"] == (PRIMARY, SIZE)
    c = controls()
    assert len(set(c.values())) == len(c)
    for i, b in record.values():
        for flag in (True, False):
            assert (old(i, flag), b) in c.values()
