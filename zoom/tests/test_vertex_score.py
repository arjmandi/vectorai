import numpy as np
import pytest

from experiments.vertices_grade import aggregate
from src.shelves_grade import NAMES
from src.vertex_score import (
    CONTRASTS,
    group,
    indices,
    paired,
    task_position,
    transitions,
)


def setup():
    b = np.array([34, 35, 35, 36, 37, 37, 37])
    methods = {v for a, c, k in CONTRASTS for v in (a, c) if v}
    panel = {v: np.zeros((len(b), len(NAMES) + 1)) for v in methods}
    for x in panel.values():
        x[:, 1] = 2
        x[:, 2] = 0.75
    panel["field"][:, 0] = np.array([6, 0, 0, 0, 1, 1, 1])
    panel["field"][:, task_position("complete8")] = b == 37
    panel["reference"][:, task_position("complete8")] = b == 36
    return b, panel


def test_merge():
    b, panel = setup()
    idx, counts = indices(b, np.ones(len(b), bool))
    np.testing.assert_array_equal(group(b)[idx], [34, 35, 35, 35, 35, 35, 36])
    assert counts == [1, 5, 1]
    out = paired(b, panel, "title", draws=500)
    assert len(out) == 18
    assert out[2]["estimate"] == pytest.approx((3 / 5 - 1) / 3)
    assert out[0]["estimate"] == pytest.approx(np.sqrt((6 + 3 / 5) / 6))
    by_question = paired(b, panel, "question", draws=500)
    assert by_question[2]["estimate"] == pytest.approx(2 / 7)
    assert by_question[0]["estimate"] == pytest.approx(np.sqrt(9 / 14))
    for row in by_question + out:
        assert row["works"] == 3 and row["requests"] == 7
        assert row["lower"] <= row["lo"] <= row["hi"] <= row["upper"]
    sensitivity = paired(b, panel, "question", drop=True, draws=50)
    assert sensitivity[2]["requests"] == 4 and sensitivity[2]["estimate"] == -0.25


def test_order_and_transitions():
    b, panel = setup()
    hops = np.array([1, 2, 2, 4, 4, 4, 4])
    valid = np.ones(len(b), bool)
    rows, editions = aggregate(b, hops, valid, valid, panel)
    assert {r["book"] for r in rows} == {34, 35, 36, "pooled", "equal"}
    assert {r["book"] for r in editions} == {34, 35, 36, 37}
    changes = transitions(b, panel, hops, valid)
    f = next(
        r
        for r in changes
        if r["reader"] == "field" and r["metric"] == "complete8" and r["subset"] == "all"
    )
    assert f["gained"] == 3 and f["lost"] == 1 and f["both"] == 0


def test_missing_energy():
    b, panel = setup()
    panel["field"][:, 1] = 0
    with pytest.raises(ValueError):
        paired(b, panel, "title", draws=1)
