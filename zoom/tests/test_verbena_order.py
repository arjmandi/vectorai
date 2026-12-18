import random
from dataclasses import replace
from itertools import product

import pytest

from src.verbena_order import Design, Menu, decide, replay, viable


def sample():
    return Menu(
        ((0, 1, 2), (3, 4), (5, 6)),
        ([[1, 1], [1, 1], [0, 0]], [[1, 1], [1, 0]]),
        ((14, 3, 1), (7, 1), (10, 4)),
        (30, 32, 28, 69, 55, 216, 217),
    )


def test_unread_stays_hidden():
    d = Design.make(sample())
    answers = [["x"]] * 7
    rec = decide(d, "contender", lambda i: (answers[i], 3))
    assert rec.path == (0, 0, 0)
    assert set(rec.bought) == {0, 3, 5}
    chosen = rec.bought
    for other in product(([], ["x"], ["x", "y"], ["z"]), repeat=4):
        rows = [["x"]] * 7
        rows[1], rows[2], rows[4], rows[6] = other
        r = decide(d, "contender", lambda i, t=rows: (t[i], 3))
        assert r.bought == chosen
        assert decide(d, "full", lambda i, t=rows: (t[i], 3)).path == rec.path
    assert viable(d.menu.edges)[0].tolist() == [True, True, False]


def test_prompts_shared_across_levels_never_paid_twice():
    m = replace(sample(), ids=((0, 1, 2), (3, 4), (5, 3)), inputs=(30, 32, 28, 69, 55, 216))
    rec, full = replay(Design.make(m), [[], ["x"], ["x"], ["z", "y"], ["z"], ["x"]], [1] * 6)
    assert rec[-1].costs[:3] == (6, sum(m.inputs), 6)
    assert full[0] == full[1]
    with pytest.raises(ValueError):
        replace(m, inputs=(3,) * 4).verify()


def test_occurrence_numbering_and_replay_are_order_invariant():
    rng = random.Random(2221)
    for i in range(80):
        q = Design.make(sample(), i)
        answers = [rng.choices("abcdefg", k=rng.randrange(26)) for _ in range(7)]
        size = [len(a) + 1 for a in answers]
        records, full = replay(q, answers, size)
        assert all(r.path == full[0] for r in records)
        assert all(r.costs[2] == sum(size[j] for j in r.bought) for r in records)
        assert all(r.costs[3] + r.costs[4] == r.costs[0] for r in records[:-1])


def test_blank_ballot_cannot_exclude_a_later_unrelated_vote():
    d = Design.make(sample())
    records, answers = replay(d, [()] * 7, [1] * 7)
    assert set(answers) == {(0, 0, 0)}
    assert all(r.costs[0] >= 6 for r in records)
