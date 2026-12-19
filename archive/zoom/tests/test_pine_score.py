import numpy as np

from src.pine import FRACTIONS, SELECTORS
from src.pine_score import NAMES, RATES, choose, contrast, indicators


def test_ties():
    x = np.zeros((6, 6))
    x[3, 3] = 2.0
    x[3, 4] = 3.0
    x[5, 3] = 2.0
    x[5, 4] = 5.0
    addresses = np.array([1, 0, 0, 1, 0, 1])
    assert choose(x, addresses).tolist() == [1, 3, 4]
    y = np.array([[0.0, 0.0], [1, 1], [1.0, 1.0], [0, 0], [1, 1], [0.0, 0.0]])
    items = indicators(x, x, np.ones(6, bool), addresses, y)
    assert items["source"].tolist() == [0.0, 0.0, 1.0]
    assert items["f1"].tolist() == [1.0, 0.0, 1.0]
    assert items["grounded"].tolist() == [0.0, 0.0, 1.0]


def test_pairs():
    y = np.array([[0.0, 0.0], [1, 1], [1.0, 1.0], [0, 0]])
    ans = np.ones((4, 6))
    teacher = ans.copy()
    teacher[:2, 1] = 0
    z = indicators(ans, teacher, np.array([True, False, True, True]), np.array([0, 1, 1, 0]), y)
    np.testing.assert_array_equal(z["lost"], [0.5, 0])
    np.testing.assert_array_equal(z["changes"], [0.5, 0])
    np.testing.assert_array_equal(z["matches"], [0, 1])


def test_difference():
    x = np.array([2, 4, 2, 3])
    samples = {}
    for model in NAMES:
        for m, f in [("full", 1.0)] + [(k, v) for k in SELECTORS for v in FRACTIONS]:
            samples[model, m, f] = {k: np.full(4, float(m == "heat")) for k in RATES}
    differences = list(contrast(samples, x, 100))
    main = [r for r in differences if r["primary"]]
    assert len(main) == 4 and all(r["low"] == r["high"] == r["change"] == 100 for r in main)
