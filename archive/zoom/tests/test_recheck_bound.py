from fractions import Fraction as F

import pytest

from experiments.recheck_bound import GROUPS, inputs, planes


def test_recorded_certificate():
    z = planes(*inputs())
    assert z["count"] == 2556
    assert F("0.01707") < z["worst"] < F("0.01708")
    assert F("774.09") < z["units"] < F("774.10")
    assert z["cheap_share_a"] + z["cheap_share_b"] + z["full_share"] == 1


def trial():
    base = dict.fromkeys(GROUPS, "0.9")
    base["units"] = "400"
    a = dict(base, name="a", units="100", hard="0.84")
    b = dict(base, name="b", units="100", f1="0.84")
    return [a, b], base


def test_known_solution():
    rows, base = trial()
    z = planes(rows, base, "a", "b")
    assert z["first_share"] == z["weight"] == F(1, 2)
    assert z["full_share"] == F(2, 3) and z["units"] == 300


@pytest.mark.parametrize("kind", ["better", "faster", "other_axis", "duplicate", "singular"])
def test_candidate_breaks_proof(kind):
    rows, ref = trial()
    if kind == "better":
        rows.append(dict(ref, name="new", units="399"))
    elif kind == "faster":
        rows.append(dict(rows[0], name="new", units="99"))
    elif kind == "other_axis":
        rows[0]["late"] = "0.7"
    elif kind == "duplicate":
        rows.append(rows[0])
    else:
        rows[1] = dict(rows[0], name="b")
    with pytest.raises((ArithmeticError, ValueError)):
        planes(rows, ref, "a", "b")
