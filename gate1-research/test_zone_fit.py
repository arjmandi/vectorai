"""Audit the costs and decisions without consulting test documents."""

import copy

import pytest
from counter_reader import DIRECT
from zone_audit import agreement, candidate_audit
from zone_fit import policies
from zone_planes import PLANS


def trace():
    return [
        dict(
            plan=j // 2, soft=bool(j % 2), calls=16, digit_mismatch=1, mismatch=2, sse=3.0, loss=0.5
        )
        for j in range(len(PLANS) * 2)
    ]


@pytest.mark.parametrize(
    "key,value",
    [
        ("plan", 1),
        ("soft", True),
        ("calls", 1),
        ("digit_mismatch", 3),
        ("mismatch", 11),
        ("loss", 0.0),
        ("sse", -1.0),
    ],
)
def test_menu_mutation(key, value):
    a = trace()
    candidate_audit(a, 10, 10)
    a[0][key] = value
    with pytest.raises(ValueError):
        candidate_audit(a, 10, 10)
    with pytest.raises(ValueError):
        candidate_audit(trace()[:-2], 10, 10)


def test_direct_selection_uses_same_loss_rule():
    fake = {
        m: (bytes([i]), dict(loss=i / 10, digit_mismatch=int(i == 0))) for i, m in enumerate(DIRECT)
    }
    fake["field"] = (b"test", dict(loss=0, digit_mismatch=0))
    p = policies(dict(base=fake, digits=fake))
    assert p["base"]["selected"] == DIRECT[0]
    assert p["digits"]["selected"] == DIRECT[1]


def test_restored_selection_needs_actual_hit_pattern():
    read = dict(
        modes=dict(base=dict(outcomes=dict(field=dict(initial_correct=12, first_edits=[0, 1]))))
    )
    src = dict(modes=dict(base=dict(outcomes=dict(field=dict(write=dict(plan=0))))))
    plan = dict(sites=[dict(hits=["prior"]), dict(hits=["field"])], all_correct=dict(field=12))
    agreement(read, src, dict(plans=[plan]))
    altered = copy.deepcopy(plan)
    altered["sites"].reverse()
    with pytest.raises(ValueError):
        agreement(read, src, dict(plans=[altered]))
