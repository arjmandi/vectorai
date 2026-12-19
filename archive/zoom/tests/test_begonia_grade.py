import numpy as np

from src.begonia_grade import counts, methods, pricing
from src.calendula_grade import COUNTS


def test_recovery_and_damage_are_distinct():
    raw = [
        dict(
            PassageID=i // 2,
            QuestionID=i // 2,
            PassageEditID=2 * (i % 2),
            sentence2="Can this happen?",
            label=v,
        )
        for i, v in enumerate(["yes", "don't know", "yes", "no", "no", "other"])
    ]

    def ans(seq):
        return np.tile(np.array(seq)[:, None, None], (1, 4, 1))

    polar = ans([0, 1, 0, 1, 1, 1])
    v = ans([0, 2, 2, 1, 1, 2])
    d = counts(raw, v, polar, polar)
    detail = dict(zip(COUNTS, d["detail"][2, 0], strict=True))
    assert d["denom"].sum(0).tolist() == [3, 1, 1]
    assert d["scope"].sum(0)[0, 0].tolist() == [1, 1, 0]
    assert detail["unknown"] == 3 and detail["unknown_right"] == 1
    assert detail["group_gained"] == detail["group_lost"] == 1
    assert detail["gained"] == detail["lost"] == 1
    assert (d["knocked"] == 1).all()


def test_charge_external_and_direct_reads():
    prices = pricing(methods())
    assert len(prices) == 736 * 4
    costs = {(t["name"], t["width"]): t["reads"] for t in prices}
    assert costs["depth_group_1_history_ten", 224] == 12
    assert costs["depth_group_1_current_ten", 224] == 6
    assert costs["full_group_10_history_zero", 224] == 40
    assert costs["full_group_10_history_zero", 48] == 20
    assert costs["full_three_96_own_zero", 224] == 32
    assert costs["polar_history", 224] == 12
    assert costs["polar_current", 224] == 6
