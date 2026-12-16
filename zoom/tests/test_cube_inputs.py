import hashlib

import pytest

from src.cube_inputs import Case, job, pick, prepare, schedule
from src.turn_brief import SHORT
from src.turns import CLOSE, OPEN


def example(i):
    return Case(25, i, "How", "What " + str(i) + "?", (2, 7, 9, 40), ("x", "y", "w", "z"))


def test_inclusion():
    loc = [[1], [6], [8]]
    assert pick([*loc, []], None) == ("absent", ())
    assert pick([*loc, [2, 3]], "yes") == ("ambiguous", ())
    assert pick([*loc, [1]], "yes") == ("coincident", ())
    for empty in ("", " ", None):
        assert pick([*loc, [2]], empty) == ("unanswered", ())
    assert pick([*loc, [2]], "yes") == ("admit", (1, 2, 6, 8))
    assert job("test") == "cube-test"
    with pytest.raises(ValueError):
        job("val")


def test_latin_blocks():
    q = [example(i) for i in range(50)]
    plan = list(schedule(q))
    assert plan == list(schedule(q))
    assert [c.index for c, _ in plan] != list(range(50))
    assert {c for c, _ in plan} == set(q)
    for begin in (0, 16, 32):
        m = [order for _, order in plan[begin : begin + 16]]
        for x in (*m, *zip(*m, strict=True)):
            assert sorted(x) == list(range(16))
    with pytest.raises(ValueError):
        list(schedule([q[0], q[0]]))


def test_prompts():
    c = example(7)
    suffix = "Question. Book is How. What 7?"
    assert c.request(0)[0] == SHORT + suffix
    assert c.request(10)[0] == SHORT + "[8] y\n\n[41] z\n\n" + suffix
    rows, fees = prepare([c], len)
    assert len(fees) == 16 and len(rows) == 1
    assert rows[0]["item"] == 2500007
    for i, t in enumerate(rows[0]["turns"]):
        src = OPEN + t["users"][0] + CLOSE
        assert t["lengths"] == [[len(src), 0]]
        assert hashlib.sha256(src.encode()).hexdigest() == fees[i]["prompt"]
        assert str(fees[i]["mask"]) == t["role"]
    for k in (-1, 16, False):
        with pytest.raises(ValueError):
            c.request(k)
    with pytest.raises(ValueError):
        prepare([c], lambda s: 17000)
    with pytest.raises(ValueError):
        Case(1, 2, "What", "Who", (2, 2, 3, 5), ("x", "a", "y", "b"))
