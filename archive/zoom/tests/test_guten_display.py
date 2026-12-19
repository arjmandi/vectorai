import numpy as np
import pytest

from src.guten import Shelf, nested
from src.guten_bank import capture
from src.guten_clauses import inputs as geometry
from src.guten_display import DIRECT, FINAL, FORECASTS, PICKS, QUANTILES, TRIALS, BookViews, encode
from src.guten_profiles import profile
from tests.test_guten_bank import Fake
from tests.test_guten_features import inputs


def panel():
    shelf = Shelf.build([" ".join(["garden. turn to it now"] * 28)] * 16)
    lib = geometry(shelf)
    q = ["good day", "garden", "How close?"]
    data = inputs()
    for k in ("cross", "modern", "reader", "whole"):
        data[k + "_work"] = np.ones((3, 20 if k == "whole" else 32, 2), int)
    z, _ = capture(Fake(), lib, q, data)
    raw = [[-1, 1], [1, 15], [-38, 39]]
    bundle = {
        k: {0: profile(raw), **{t: profile(raw, k=t, method="compact") for t in QUANTILES}}
        for k in ("initial", "all")
    }
    return z, shelf.n, bundle


def test_sizes():
    assert len(FORECASTS) == len(PICKS) == 30
    assert len(DIRECT) == 52 and len(TRIALS) == 179 and len(FINAL) == 187
    assert len(set(FINAL)) == len(FINAL)
    assert set(FORECASTS).isdisjoint(DIRECT)


def test_locked():
    z, n, b = panel()
    v = encode(z, n, b)
    for k in ("plan_blend_clause", "plan_rank_empirical", "plan_center_point"):
        y = encode(z, n, b, k)
        assert np.array_equal(v.starts, y.starts[:, : len(TRIALS)])
        assert np.array_equal(v.gain, y.gain[:, : len(TRIALS)])
        idx = [FINAL.index(i) for i in FORECASTS + DIRECT]
        assert nested(y.starts[:, idx], n).all()
        a = y.starts.copy()
        a[0, 0] = [0, 1, 1]
        with pytest.raises(ValueError):
            BookViews(FINAL, a, y.gain).audit(n, k)


def test_unpaid_values():
    z, n, b = panel()
    before = encode(z, n, b)
    # Changing paid scores after the first four cannot affect an earlier display.
    for name in ("read_middle", "read_rank", "read_center"):
        z[name][:, 4:] += 100
    after = encode(z, n, b)
    for k in ("read1", "read2", "read4", "initial", "plan_blend_clause"):
        j = TRIALS.index(k)
        assert np.array_equal(before.starts[:, j], after.starts[:, j])
