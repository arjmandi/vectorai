import numpy as np
import pytest

from src.lilac import Input
from src.lilac_grade import METHODS, evaluate, loose, normalized, predictions, report


def fixture(books=9):
    raw = []
    for i in range(books):
        for j in range(4):
            raw.append(
                dict(
                    PassageID=i,
                    QuestionID="q",
                    PassageEditID=j,
                    sentence2="Question?",
                    label=("YES", "YES", "NO", "DON’T KNOW")[j],
                )
            )
        raw.append(
            dict(PassageID=i, QuestionID="z", PassageEditID=3, sentence2="Which?", label="a row.")
        )
    return raw


def test_independent_inputs_and_eligibility_preconditions():
    x = [Input("The farmer paid.", "Who?")]
    a = predictions("test", np.zeros((1, 3, 2)), ["a row"], x)
    assert a["forced"] == a["joint"] == a["polar_difference"] == ["no"]
    assert a["ternary"] == ["yes"] and a["greedy"] == ["a row"]
    with pytest.raises(ValueError):
        predictions(
            "test",
            np.zeros((1, 3, 2)),
            [""],
            [Input("Kim did leave. Zoe did not leave.", "Did Zoe leave early?")],
        )


def test_all_available_complete_and_pair_denominators_are_distinct():
    raw = fixture()
    out = {m: ["yes"] * len(raw) for m in METHODS}
    out["greedy"] = ["yes", "Yes", "no", "don't know", "row"] * 9
    stats, rows = report(evaluate(raw, "test", out), "test")
    r = stats[-1]
    assert r["accuracy"] == 36 and r["normalized"] == 45
    assert (r["n"], r["groups"], r["complete"], r["available"], r["quartets"]) == (45, 18, 9, 9, 9)
    assert r["uncovered"] == 9 and r["affirmative_n"] == 9
    assert (
        stats[0]["paraphrase"] == 9
        and stats[0]["quartets"] == 0
        and stats[0]["affirmative_stable"] == 9
    )
    assert len(rows) == 63
    assert all(
        r["delta"] == r["lo"] == r["hi"] == 0
        for r in rows
        if r["subject"] == "joint" and r["against"] == "forced"
    )


def test_punctuation_and_articles_remain_separate():
    assert normalized("  It   ISN’T.") == "it isn't."
    assert loose("a row.") == "row"
    assert normalized("a row.") != "row"
    r = fixture(1)
    r[-1]["label"] = "a"
    assert evaluate(r, "test", {"blank": [""] * 5})[0]["normalized"] == 0
