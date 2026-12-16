from itertools import product

import numpy as np
import pytest

from src.scatter_grade import cross, envelope, pairs, purchases
from src.scatter_policy import WIDTHS, prefix


@pytest.mark.parametrize("depth", WIDTHS)
def test_group(depth):
    s = np.tile(np.arange(512, 0, -1), (33, 1))
    w = np.tile(np.arange(1, 513), (33, 1))
    mask = prefix(s, depth)
    v = purchases(s, mask, w, depth, "prefix")
    np.testing.assert_array_equal(v["checks"], depth)
    np.testing.assert_array_equal(v["tokens"], depth * (depth + 1) // 2)
    if 8 < depth < 512:
        m = mask.copy()
        m[-1, depth - 1] = False
        m[-1, depth] = True
        m[0, depth - 1] = False
        with pytest.raises(ValueError):
            purchases(s, m, w, depth, "update")
    mask[0, 0] = False
    with pytest.raises(ValueError):
        purchases(s, mask, w, depth, "rank")


@pytest.mark.parametrize("limit", [8, 12, 24, 64, 96, 189.5, 512, 999])
def test_envelope(limit):
    m = {
        f"{kind}_{d}": dict(price=d, metric=float(d == 512))
        for kind, d in product(("bins", "continuous"), WIDTHS)
    }
    out = envelope(m, limit, "metric")
    assert out["best"] == pytest.approx(min((limit - 8) / 504, 1))
    assert out["cost"] <= limit
    with pytest.raises(ValueError):
        envelope(m, 7, "metric")


def test_cross():
    complete = {
        k: np.array([False, True, False])
        for k in (
            "bins_64",
            "continuous_64",
            "update_64",
            "bins_512",
            "continuous_512",
            "previous_local_64",
        )
    }
    pools = {"primary": np.ones(3, bool), "four": np.array([False, True, True])}
    rows = cross(complete, np.array([False, True, True]), pools)
    assert len(rows) == 72 and all(v["both"] == v["missed"] == 1 for v in rows)
    with pytest.raises(ArithmeticError):
        cross(complete, np.zeros(3, bool), pools)
    assert len(pairs()) == 26
