"""Crossed readers must preserve the paid body, fitted lift and paired labels."""

import numpy as np
import pytest

pytest.importorskip("mlx.core")

from angular_wire import write
from counter_angles import joined
from counter_cross import confirm, switch
from counter_cross_report import ARMS, EDGES, MEASURES, margins, per_date, responses, transitions
from counter_reader import flat, tag
from test_counter_score import fixture
from test_relation import inputs


@pytest.mark.parametrize("soft", [False, True])
def test_paid_header(soft):
    p, g, x = inputs(42)
    w, _ = write(p, g, x, 148, level=1, gain=12, slope=24.0, divisor=128, profile="active", shift=0)
    _, b = flat(tag(w, "field", soft))
    other = switch(b, dict(soft=soft), "prior")
    assert other[32:] == w[32:] and flat(other) == ("prior", b)
    with pytest.raises(ValueError):
        switch(b, dict(soft=not soft), "prior")


def test_crossed_menu_and_error():
    slot = dict(profile="active", shift=0, soft=False, sse=12.0)
    writer = dict(index=0, **slot)
    original = dict(write=writer)
    direct = dict(write=dict(choices=[dict(slot)]))
    rows = dict(outcomes=dict(field=original, prior=direct))
    confirm(dict(sse=12.0), rows, "field", "prior")
    with pytest.raises(ValueError):
        confirm(dict(sse=12.1), rows, "field", "prior")
    writer["soft"] = True
    with pytest.raises(ValueError):
        confirm(dict(sse=12.0), rows, "field", "prior")


def test_each_site_and_question_stays_paired():
    row = fixture(1)
    for s in row["sides"].values():
        s["outcomes"] = {k: s["outcomes"][k.rsplit("_", 1)[1]] for k in ARMS}
        for e in s["outcomes"].values():
            e["first_edits"] = [1, 1]
    q = responses(row)
    sites = per_date(row)
    assert len(sites) == 2 and sum(x["field_field"] for x in sites) == 1
    assert sum(x["field_field_first"] for x in sites) == 2
    assert transitions(q)["replace_both"] == dict(retained=1, gained=2, lost=0, neither=0)
    assert transitions(q)["replace_plan_prior_reader"]["retained"] == 3
    row["sides"]["before"]["outcomes"]["prior_field"]["trace"][1]["qid"] = "changed"
    with pytest.raises(ValueError):
        responses(row)


def test_gain_sign():
    stats = {m: {k: np.full(101, float(j)) for k in MEASURES} for j, m in enumerate(ARMS)}
    x = list(margins(stats))
    assert len(x) == len(EDGES) * len(MEASURES)
    result = {r["metric"]: r["gain"] for r in x if r["contrast"] == "replace_both"}
    assert result["rrse"] == -3 and result["both"] == 3


def test_unique_sign_flip():
    rows = []
    for arm in ARMS:
        a, b = arm.split("_")
        for side in ("before", "after"):
            rows.append(
                dict(
                    i=0,
                    site=35,
                    side=side,
                    writer=a,
                    reader=b,
                    correct=int(side == "before" or b == "prior"),
                    target=1,
                    available=True,
                    compatible=True,
                    alternatives=1,
                    signs=6,
                )
            )
    report = joined(rows)
    assert report[0]["errors"] == {"unique": 1}
    assert report[1]["target_correct"] == 1 and report[1]["signs"] == 12
    with pytest.raises(ValueError):
        joined(rows + rows)
