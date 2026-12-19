"""Tampered public receipts cannot silently change the choice of a solver."""

import pytest

from experiments.fast_quote_replay import read, replay, solver_audit, timing


def test_released():
    assert replay() == "metal"


@pytest.mark.parametrize(
    "part, field, value",
    [
        ("times", "slot", "8"),
        ("times", "padded", "476532"),
        ("times", "total", "0.001"),
        ("times", "rep", "2"),
        ("impact", "median", "0.1"),
        ("impact", "changed_logits", "1429597"),
        ("impact", "coordinates", "2"),
        ("impact", "returns", "5"),
        ("impact", "price_error", "0.0"),
        ("impact", "changed_features", "-1"),
    ],
)
def test_changed_time(part, field, value):
    raw = read("source")[0]
    t = read("gpu_times")
    i = read("gpu_impact")
    if part == "times":
        t[0][field] = value
    else:
        i[2][field] = value
    with pytest.raises(ValueError):
        timing("gpu", t, i, raw)


@pytest.mark.parametrize(
    "field, value",
    [
        ("method", "host"),
        ("length", "0"),
        ("paths", "191"),
        ("constant", "2"),
        ("error", "0.002"),
        ("residual", "nan"),
    ],
)
def test_changed_solve(field, value):
    rows = read("gpu_solves")
    rows[2][field] = value
    with pytest.raises(ValueError):
        solver_audit(rows, True)
