from fractions import Fraction

import pytest

from src.cube_diagnose import inspect


def test_tied():
    v = [Fraction(1, 3)] * 16
    s, c, fits = inspect(v)
    assert s["all_monotone"] == s["any_path"] == s["best_path"] == 1
    assert s["good_orders"] == 24 and not s["credit_l1"]
    assert c["integrated"] == "0 0 0 0"
    assert all(r["match"] == 16 and not r["mse"] for r in fits)


def test_dip():
    v = [Fraction(k == 1) for k in range(16)]
    s, c, fits = inspect(v)
    assert s["all_monotone"] == 0 and s["any_path"] == 1
    assert s["best_path"] == 1 and s["good_orders"] == 18
    assert s["down"] == 3 and s["mono_error"] == 0.5
    assert int(c["pair"].split()[0]) == 1
    assert fits[0]["match"] == 0 and fits[-1]["match"] == 16
    with pytest.raises(ValueError):
        inspect(list(map(float, v)))


def test_non_nested():
    v = [max(Fraction(i & 1, 2), Fraction(i & 6 == 6)) for i in range(16)]
    s, _, _ = inspect(v)
    assert s["all_monotone"] == 1
    assert s["nesting_regret"] == s["nesting_sum"] == 0.5
