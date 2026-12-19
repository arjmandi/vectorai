"""Cross-rate losses are retained, even under monotone state error."""

import copy

import pytest
from rate_transition import compare, transition


def sample(high):
    def model(y, t):
        return dict(
            nq=2,
            tokens=10,
            top1=9 if high else 7,
            sse=1 if high else 5,
            verified=y + t,
            trace=[dict(qid=str(i), verified=a, range=[1 - a, 4]) for i, a in enumerate((y, t))],
        )

    return dict(
        lock="01",
        uid="x",
        questions=2,
        target="target",
        group="group",
        i=0,
        energy=1.0,
        cap=33 + int(high),
        teacher=model(1, 0),
        selected="a" if high else "b",
        outcomes=dict(
            field=model(int(not high), int(high)), a=model(1, int(high)), b=model(int(not high), 1)
        ),
    )


def test_diagnostic():
    a, b = sample(False), sample(True)
    out = compare([a], [b], ("a", "b", "selector"))
    d = out["diagnostic"]
    assert d["best"] == ["b", "a"]
    assert d["margin_change"]["points"] == 0 and d["margin_change"]["lo"] == 0
    f = out["rows"][0]
    assert f["gain_extra"] == f["loss_improved_both"] == f["loss_teacher"] == 1
    assert out["rows"][-1]["both"] == 2


@pytest.mark.parametrize("key", ["uid", "group", "target", "questions", "energy", "lock"])
def test_mismatched_cases(key):
    a = sample(False)
    b = copy.deepcopy(sample(True))
    b[key] = None
    with pytest.raises(ValueError, match="Different source"):
        transition(0, a, b, "field", {})


def test_mismatched_teacher():
    a, b = sample(False), sample(True)
    b["teacher"]["trace"][1]["verified"] = 1
    with pytest.raises(ValueError, match="Unmatched"):
        transition(0, a, b, "field", {})
