import numpy as np
import pytest
from test_cedar_schedule import settings
from test_spruce_service import Mock, example

from experiments.cedar_live import describe
from experiments.cedar_live_report import fastest
from experiments.defer_live import orders
from experiments.defer_live_grade import inspect_current
from src.cedar_schedule import reconstruct
from src.cedar_service import serve
from src.spruce_service import serve as previous


def test_order():
    suite, _ = settings()
    panel = describe(suite)
    assert len(panel) == 30
    assert sum(x["fixed"] for x in panel) == 10
    assert sum(x["primary"] for x in panel) == panel[0]["primary"] == 1
    blocks = list(orders(list(range(60)), suite))
    assert sorted(k for k, _ in blocks) == list(range(60))
    for group in (blocks[:30], blocks[30:]):
        for i in range(30):
            assert {sequence[i] for _, sequence in group} == set(suite)


@pytest.mark.parametrize(
    "name",
    [
        "twice_sort_8",
        "twice_enclose_0",
        "batch_sort_8",
        "one_sort_8",
        "heat_option",
        "heat_twice",
        "fixed0",
        "fixed3",
        "next_1_8_6",
        "second_1_8_5",
    ],
)
def test_delivery(name):
    suite, trained = settings()
    rule = suite[name]
    q, index, source = example()
    y = serve(rule, source, Mock(), index, q, trained)
    x = y.inputs
    assert y.proof.audit(x) == len(q)
    inspect_current(x, y.stats, rule)
    assert reconstruct(rule, trained, x["prior"], x["paid"], x["history"]) == y.stats["pairs"]
    if rule.solver == "gap":
        old = previous(rule.rule, source, Mock(), index, q, True)
        for k in old.inputs:
            np.testing.assert_array_equal(old.inputs[k], x[k])
        assert old.stats["output"] == y.stats["output"]


def test_comparator_and_missing():
    names = ["twice_sort_8", "twice_merge_8", "twice_enclose_128", "next_1_8_6", "fixed0", "fixed1"]
    fixed = np.array([k.startswith("fixed") for k in names])
    hits = np.array(
        [
            [810, 810, 800, 807, 502, 809],
            [810, 810, 802, 800, 508, 799],
            [810, 810, 808, 810, 502, 805],
        ]
    )
    times = np.array([[2, 1, 3, 4, 0.5, 6]] * 3)
    target = np.array([860, 871, 860])
    rows = fastest(names, hits, times, target, target, fixed)
    a, b, c = rows[:3]
    assert a["control"] == b["control"] == "next_1_8_6"
    assert c["control"] == "fixed1" and c["missing"] == 2
    assert a["ratio_n"] == 1 and a["ratio"] == 2 and a["ratio_low"] == 1.5
    assert all(r["passed"] for r in rows)
