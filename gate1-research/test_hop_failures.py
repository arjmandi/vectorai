"""Separate exact words from support evidence and dependent-step mistakes."""

import pytest
from hop_failures import label, stage
from hop_report import RIVALS


def test_disjoint_reasons():
    x = dict(verified=0, possible=1, evidence=1, whole=0)
    assert label(x, False) == "evidence_only"
    assert label(x, True) == "exact_words"
    assert label(dict(x, whole=1), False) == "exact_paragraph"
    assert label(dict(x, evidence=0), False) == "missing_evidence"
    assert label(dict(x, possible=0, evidence=0), False) == "unavailable"
    assert label(dict(x, verified=1), False) == "verified"


def minimal():
    t = dict(
        verified=0, possible=1, evidence=1, whole=0, a=1, b=2, in_paragraph=1, located=0, exact=0
    )
    base = dict(n_steps=2, correct=3, pieces=4, sse=1.0, trace=[dict(t) for _ in range(3)])
    raw = dict(base, correct=4, sse=0.0, trace=[dict(t) for _ in range(3)])
    return dict(
        source=dict(i=0, group=1),
        selected="single",
        outcomes={k: base for k in ("field", *RIVALS)},
        teacher=raw,
        wording=raw,
    )


def test_failed_parent_is_not_a_cause():
    doc = minimal()
    prompts = ["q", "first?", "where is #1?"]
    row = stage(doc, "field", prompts, 2)
    assert row["dependent"] == row["parent_missed"] == 1
    assert row["label"] == "evidence_only"
    assert stage(doc, "wording", prompts, 0)["exact_state"] == 0
    with pytest.raises(ValueError):
        stage(doc, "field", ["q", "first", "#2"], 2)
    doc["outcomes"]["field"]["correct"] = 4
    doc["outcomes"]["field"]["trace"][2]["a"] = 0
    with pytest.raises(ValueError):
        stage(doc, "field", prompts, 2)
