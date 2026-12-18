from types import SimpleNamespace

import numpy as np
import pytest

from src.chervil_field import NO, YES
from src.ginger import Source
from src.ginger_labels import Gold, choices, evaluate, overlap, shown
from src.ginger_stats import SCREENS, H, compare, controls, fractions


def source():
    text = "She did not return. “Zoë!” went home to him."
    raw = text.encode()
    return Source.make(
        dict(
            id=3,
            title="Demo",
            question="Who did go?",
            plaintext=text,
            ranges=[(0, 19), (20, len(raw))],
        )
    )


def labels(s, records):
    p, a, b, v = zip(*records, strict=True)
    return Gold.make(
        s,
        {
            "id": 3,
            "annotations": dict(
                passage_answer_candidate_index=p,
                minimal_answers_start_byte=a,
                minimal_answers_end_byte=b,
                yes_no_answer=v,
            ),
        },
    )


def test_two_votes_do_not_have_to_agree():
    s = source()
    a = s.raw.index(b"Zo")
    b = a + len("Zoë".encode())
    g = labels(s, [(1, a, b, "NONE"), (0, -1, -1, "NO"), (-1, -1, -1, "none")])
    assert g.answer == {(a, b), NO} and g.parent == {0, 1}
    assert (0, (a, b)) not in g.pairs
    assert g.book[0][(a, b)] == ((4, 5),)
    assert overlap((a, b + 2), g.answer) == pytest.approx(8 / 10)
    assert overlap(NO, g.answer) == 1 and overlap(YES, g.answer) == 0
    assert overlap(None, g.answer) == 0
    g = labels(s, [(1, a, b, "NONE"), (0, -1, -1, "NONE"), (-1, -1, -1, "none")])
    assert not g.answer and g.parent == {0, 1} and not g.book[0]


def test_hidden_gap_and_byte_punctuation():
    s = source()
    e = SimpleNamespace(unit=(((4, 5), (6, 7)), ((4, 5),)), src=np.array([[1, 4, 9], [0, 0, 4]]))
    p, t, u = choices(e, s, np.array([[0, 0], [0, 1], [1, NO], [-1, -1]]))
    a, b = p[2][1]
    assert s.raw[a:b].decode() == "Zoë"
    g = labels(s, [(1, a, b, "NONE"), (0, -1, -1, "NO"), (-1, -1, -1, "none")])
    q = evaluate(p, g)
    assert (
        q.shape == (4, 3, 10)
        and q[:, 1, 3].tolist() == [0, 0, 1, 0]
        and q[:, 2, 3].tolist() == [0, 1, 1, 0]
    )
    z = np.full((4, 3, 2, 2), -1, "i")
    z[:, 0, :] = [(4, 5), (6, 7)]
    z[:, 1, 0] = [4, 7]
    z[:, 2, 0] = [0, 9]
    r = shown(z, g, p, t, u, q, np.arange(4))
    assert r["given"].tolist() == [
        [False, True, True],
        [True] * 3,
        [False, False, True],
        [False] * 3,
    ]
    assert r["trim_aligned"][1].tolist() == [False, False, True]
    assert r["correct"].sum() == 1 and r["trim_correct"].sum() == 4
    assert r["literal"].sum() == 5 and r["verdict"].sum() == 1


def test_reselection_and_fixed_policy_differ():
    assert H not in controls()["all"] and H not in controls()["direct"]
    a, b = controls()["direct"][:2]
    x = np.zeros((4, len(SCREENS), 3), "i")
    x[:2, a, 0] = 1
    x[2:, b, 0] = 1
    x[:, H, 0] = 1
    x[:, b, 1] = 1
    r = {
        k["width"]: k
        for k in compare("toy", np.ones(4, "i"), x, draws=500)
        if k["against"] == "direct"
    }
    assert r["48"]["delta"] == 50 and r["48"]["lo"] == 0 and r["48"]["hi"] == 50
    assert r["mean"]["delta"] == pytest.approx(-100 / 6)
    x[:2, a, 0] = 0
    x[:, a, 0] = 1
    r = {
        k["width"]: k
        for k in compare("toy", np.ones(4, "i"), x, draws=150)
        if k["against"] == "direct"
    }
    assert r["fixed"]["delta"] > r["mean"]["delta"]
    assert fractions(np.array([4.0, 2.0, 1.0, 1.5])).tolist() == pytest.approx([100 / 3, 50])
