from copy import deepcopy

import pytest
from counter_failures import entry


def case():
    arm = dict(
        top1=7, tokens=7, edits=[0, 1], sse=0.0, trace=[dict(qid="a", verified=1, range=[4, 5])]
    )
    return dict(
        i=2,
        positions=[1, 4],
        sides={s: dict(outcomes={"field": deepcopy(arm)}) for s in ("before", "after")},
    )


def test_each_failure_is_assigned_once():
    row = case()

    def result():
        return entry(row, "field", 0, (3, 6))

    assert result()["label"] == "both"
    after = row["sides"]["after"]["outcomes"]["field"]
    after["trace"][0]["verified"] = 0
    assert result()["label"] == "all_exact" and result()["wrong_side"] == "after"
    after["sse"] = 0.5
    assert result()["label"] == "words_exact"
    after["top1"] = 6
    assert result()["label"] == "date_only_known"
    after["edits"][1] = 0
    assert result()["label"] == "date_missing"
    after["trace"][0]["verified"] = 1
    with pytest.raises(ValueError):
        result()
    with pytest.raises(ValueError):
        entry(row, "field", 0, (0, 7))
