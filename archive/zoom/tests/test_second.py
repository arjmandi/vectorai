from types import SimpleNamespace

import numpy as np
import pytest

from experiments.second_clock import MAIN
from experiments.second_times import eligible, field, intervals
from src.fact_answer import Dictionary
from src.fact_history import Registry
from src.fact_queries import Forms
from src.follow import EMPTY, Saved, leaf, views
from src.intent_live import compile_all
from src.second import answer, follow, initial, scarce, select
from src.twowiki import Problem


def test_select_two_nonoverlapping_lists():
    old = ["A", "B", "C", "D", "E"]
    new = [" a  ", "Be", " be ", "de", "new"]
    ids = select(old, new, [True] * 4 + [False], 2)
    assert 0 not in ids and 4 not in ids and 3 in ids
    with pytest.raises(ValueError):
        select(old, new, [True] * 5, 4)
    with pytest.raises(ValueError):
        select(old, new, [True] * 4, 1)


def test_tolerance_is_per_contract():
    expected = (0.7, 0.8, 0.9)
    for value in (0, 1, 2):
        test = list(expected)
        test[value] -= 0.01
        assert eligible(test, expected, (expected, expected))
        test[value] -= 0.00001
        assert not eligible(test, expected, (expected, expected))
        assert not eligible(expected, test, (expected, expected))


def test_grade_requires_correct_offsets_and_roles():
    table = {"Light": ["Jan and John"], "J": ["Born 1945."]}
    labels = {"Light": None, ("Light", "father"): ((0, 8, 12),)}
    item = leaf("Light", "father", (0, 8, 12, "John"))
    assert field(item, "John", table, labels, None)[:4] == (1, 1, 1, 1)
    assert field(item, "John", table, labels, {"Light", "J"})[:4] == (1, 1, 0, 0)
    assert field(EMPTY, "John", table, labels, None) == (0, 0, 0, 0, 1)
    wrong = leaf("Light", "spouse", (0, 8, 12, "John"))
    assert field(wrong, "John", table, labels, None)[:4] == (1, 1, 0, 0)
    broken = leaf("Light", "father", (0, 0, 3, "John"))
    with pytest.raises(ValueError):
        field(broken, "John", table, labels, None)


def test_shared_repetitions_do_not_inflate_block_count():
    arms = [
        "fixed.fresh",
        "direct.reuse",
        "direct.fresh",
        MAIN,
        "fixed.single",
        "short.fresh",
        "short.reuse",
        "pair.fresh",
        "pair.reuse",
        "source.fresh",
        "source.reuse",
    ]
    costs = {
        k: dict(
            warm=np.array([1.0, 2.0, 3.0]) * v,
            pair=np.array([2.0, 3.0, 5.0]) * v,
            cold=np.array([3.0, 3.0, 6.0]) * v,
        )
        for v, k in enumerate(arms, 1)
    }
    grades = [dict(arm=k, sufficient=k in [MAIN, "direct.fresh"], strict=k == MAIN) for k in arms]
    rows = intervals(grades, costs, 100)
    for row in rows:
        assert row["blocks"] == 3
        assert row["lo"] == pytest.approx(row["hi"])
        if row["comparison"] in ("closest", "sufficient", "local", "fresh_sufficient"):
            assert row["best"] == "direct.fresh"
        elif row["comparison"] == "strict":
            assert row["best"] == MAIN


def test_peak_reader_can_answer_and_reuse_a_quote():
    q = Problem("Who is the father of Lex?", ("Lex",), (("Child of Ron",),))
    slot = (0, 9, 12, "Ron")
    calls = []

    def quote(jobs):
        calls.extend(jobs)
        return [slot] * len(jobs)

    r = SimpleNamespace(
        registry=Registry({}, {}, {}),
        writer=SimpleNamespace(quote=quote),
        config=SimpleNamespace(method="one"),
        router=SimpleNamespace(forms=Forms({})),
        dictionary=Dictionary({}, {}, {}),
    )
    ops = compile_all(r, [q])
    x = scarce(r, [q], ops)
    assert x == [leaf("Lex", "father", slot)] and len(calls) == 1
    prior = Saved.from_answer(q, x[0])
    y, hits = answer(r, [q], ops, [prior], "reuse")
    assert y == x and hits == [True] and len(calls) == 1
    assert views(q)["Lex"] == q.sentences[0]
    with pytest.raises(ValueError):
        follow(r, [], [prior], "fresh", 1)
    with pytest.raises(ValueError):
        follow(r, [q], [], "reuse", 1)
    with pytest.raises(ValueError):
        scarce(r, [], ops)
    assert initial(r, [], 128)[0] == []
