import numpy as np
import pytest

from src.revision_area import Menu
from src.revision_audit import aggregate, finite_case, split


def test_reversal():
    x, y = finite_case()
    assert x["correct"] == 14 and y["correct"] == 12
    assert y["brier"] < x["brier"]
    assert y["expected"] - x["expected"] == 4


def m(p, e):
    return Menu(tuple(range(len(p))), tuple((i, i + 1) for i in range(len(p))), np.array(p), e)


@pytest.mark.parametrize("seed", range(56))
def test_all_changes(seed):
    rng = np.random.default_rng(seed)
    n = seed % 10
    a = m(rng.random(n), rng.random())
    b = m(rng.random(n + 3), rng.random())
    g = set(np.flatnonzero(rng.random(n + 5) > 0.65))
    panel, values = split(a, b, g)
    rows, total = aggregate(panel[None], values[None], np.array([1.0]))
    assert values[4] < 1e-12
    assert total["real"] == pytest.approx(total["estimated"] + sum(r["residual"] for r in rows))
    with pytest.raises(ValueError):
        split(b, a, g)


def test_orientation():
    a, b = m([0.6], 0.3), m([0.42], 0.55)
    matrix, x = split(a, b, {0})
    assert np.allclose(matrix[:, 1], [0.0, 1.0, 1.0, 0.0])
    assert x[0] == pytest.approx(0.13) and x[1] == pytest.approx(-1)
    assert x[2] == pytest.approx(-1.13)
