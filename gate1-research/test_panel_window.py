"""Verify per-window score offsets, null normalization and an unaffected span."""

import numpy as np
import pytest
from panel_window import comparison, measure


def test_measure():
    out = []
    for i in range(4):
        a, b = np.zeros(326), np.zeros(326)
        a[0], b[0] = 4, 1
        a[4 + i], b[5 + i] = 5, 6
        a[-1] = b[-1] = 50
        out.append((a, b))
    rows = measure(out, 400, 1, 4)
    assert [r["span"] for r in rows] == [[2, 4], [83, 85]]
    assert [r["score"] for r in rows] == [6, 6]
    assert [r["stop"] for r in rows] == [320, 400]


def test_difference():
    good = dict(start=0, stop=320, span=[2, 4], raw=12, null=4, score=8)
    previous = dict(start=240, stop=560, span=[331, 350], raw=11, null=4, score=7)
    next_row = dict(previous, raw=12.5, null=3.5, score=9)
    row = comparison([good, previous], [good, next_row], 440, [[2, 4]])
    assert row["same"] and row["initial_margin"] == -1
    assert row["final_margin"] == 1 and row["raw_gain"] == 1.5 and row["null_gain"] == 0.5
    with pytest.raises(ValueError, match="Unaffected"):
        comparison([good, previous], [good, next_row], 30, [[2, 4]])
    with pytest.raises(ValueError, match="boundaries"):
        comparison([good, previous], [good, dict(next_row, start=400)], 450, [[2, 4]])
