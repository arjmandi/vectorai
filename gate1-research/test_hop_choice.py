"""Only synthetic and development examples. No public checkpoint or corpus needed."""

import json

import numpy as np
import pytest
from hop_choice import ARMS, DIRECT, RIVALS, cap
from hop_extended import check_nested, enlarged
from hop_grade import support
from hop_inventory import document
from hop_report import FAMILY, PRIMARY, summarize
from hop_trial import check_score, receipt
from test_hop import example


def test_paid_limits():
    assert len(ARMS) == 16 and len(DIRECT) == 15 and len(set(RIVALS)) == 16
    assert "field" not in RIVALS and "selector" in RIVALS and FAMILY == 2 * len(PRIMARY) == 22
    assert cap(1454, "floor") == 1850 and cap(1536, "fixed") == 2048
    for n in range(1, 1537):
        assert 0 <= 8 * (cap(n, "floor") - 32) - 10 * n <= 7
        assert cap(n, "floor") < cap(n, "fixed")
    for args in [(1537, "floor"), (0, "fixed"), (42, "wrong")]:
        with pytest.raises(ValueError):
            cap(*args)


def test_receipt_sorted_and_tamper():
    row = dict(sample=3, item={"correct": 0, "answer": "å"}, time=1e-6)
    row["receipt"] = receipt(row)
    other = json.loads(json.dumps(row, sort_keys=True))
    assert receipt(other) == row["receipt"]
    other["item"]["correct"] += 1
    assert receipt(other) != row["receipt"]


def test_nested_loss_from_early_error():
    doc, tok, _ = example()
    doc["paragraphs"][0]["paragraph_text"] = (
        "early " * 120 + doc["paragraphs"][0]["paragraph_text"] + " later" * 130
    )
    raw = np.array(tok.encode(document(doc)).ids)
    truth = support(tok, raw, doc)
    coords = [x["exact"][0] for x in truth]
    x = enlarged(tok, raw, raw, coords, truth)
    x["sse"] = 0.0
    check_score(x, dict(n=len(raw), steps=2))
    assert x["step_224"] == 2
    altered = raw.copy()
    altered[coords[1][0] - 40 * 6] = ord("Z")
    y = enlarged(tok, raw, altered, coords, truth)
    y["sse"] = 1.0
    check_score(y, dict(n=len(raw), steps=2))
    assert y["trace"][1]["levels"] == [1, 0, 0]
    y["trace"][1]["levels"] = [1, 0, 1]
    with pytest.raises(ValueError):
        check_nested(y)


def test_pooled_denominators():
    # Build graded records from variable counts. Counts pool over steps and pieces.
    from hop_report import FIELDS

    x = {k: 0 for k in FIELDS}
    x.update(
        method="field",
        group=0,
        i=0,
        center=1.0,
        energy=5.0,
        answer_f1=1.0,
        normalized=1,
        orig_paragraph=1,
        exact=1,
        step_f1=2.0,
        n_steps=2,
        steps=2,
        pieces=10,
        correct=10,
    )
    y = dict(x, group=1, i=1, center=3.0, sse=1.0, n_steps=4, steps=0, pieces=40, correct=0)
    z, _ = summarize([x, y], np.array([[1.0, 1.0], [0, 2.0]]))
    assert np.allclose(z["steps"], [100 / 3, 0])
    assert np.allclose(z["correct"], [20, 0])
    assert np.allclose(z["rrse"], [50, 100 / np.sqrt(3)])
