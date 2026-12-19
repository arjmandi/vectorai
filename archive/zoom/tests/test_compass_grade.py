import numpy as np
import pytest

from experiments.compass_grade import PAIRS, SCORES, estimates, paired, summary


def panel(n):
    v = np.ones((n, len(SCORES) + 1))
    v[:, 1] = 4
    v[:, 2] = 0.5
    output = {k: v.copy() for k in ("vector", "field", "other", "reference")}
    output["field"][:, 0] = 0.25
    output["field"][:, 2] = 0.75
    output["reference"][:, 0] = 0
    return output


def test_ratio():
    x = panel(8)
    x["field"][2, 0] = 4.25
    assert estimates(x["field"].mean(axis=0))[0] == pytest.approx(np.sqrt(0.75 / 4))
    with pytest.raises(ValueError):
        estimates(np.zeros(4))


def test_pairs():
    c = paired(panel(12), [2, 5, 4, 1], draws=530)
    assert len(c) == len(PAIRS) == 6
    for s, target in zip(c, [-0.25, 0.25, -0.25, 0.25, 0.0, 0.0], strict=True):
        np.testing.assert_allclose(
            [s[k] for k in ("delta", "lower", "upper", "lo", "hi")], target, atol=1.0e-13
        )


def test_by_title():
    x = panel(9)
    x["field"][3:, 0] = 1.25
    rows = paired(x, [3, 6], draws=211)
    assert rows[0]["lower"] == pytest.approx(rows[0]["upper"])
    assert rows[0]["delta"] == pytest.approx(rows[0]["upper"])
    summary_rows = summary(12, x, np.array([1, 4, 4, 4, 3, 4, 4, 4, 4]))
    assert len(summary_rows) == 8 and summary_rows[1]["n"] == 7
    with pytest.raises(ValueError):
        paired(x, [3, 5], draws=100)
