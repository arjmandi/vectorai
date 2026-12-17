import numpy as np
import pytest

from src.fable_model import RULES
from src.fable_view import MODES, book, charges, choose, direct_names, greedy, measure, methods


def fake():
    g = np.random.default_rng(1287)
    n = 6
    m = 7
    a = g.normal(size=(m, n))
    r = np.triu(g.random(size=(m, n, n)), 1)
    r[:, :-1] /= r[:, :-1].sum(-1, keepdims=True)
    x = dict(first=a, sample=0.5 - a, member=a - 1, more=0.3 * a, reach=r)
    return np.array([65, 80, 330, 100, 240, 45]), {"bm25": a}, x


def test_preference_and_selection():
    p = direct_names("word")
    score = {k: dict(complete=0.2, fraction=0.4, words=100) for k in (*RULES, *p)}
    key = choose(score, "word")
    assert key == {"path": list(RULES)[0], "direct": "bm25"}
    score[p[-1]]["words"] = 99
    assert choose(score, "word")["direct"] == p[-1]
    score[p[1]]["fraction"] = 0.40001
    assert choose(score, "word")["direct"] == p[1]
    score[p[2]]["complete"] = 0.20001
    assert choose(score, "word")["direct"] == p[2]


def test_empty_and_dropped():
    words = np.array([220, 181, 300])
    cap = MODES["capped"]
    mask = greedy(np.array([[0.9, 0.7, 0.4]]), words, cap)
    assert np.array_equal(mask, [[2, 2, 7]])
    assert np.array_equal(charges(mask, words, cap)[0], [[181, 181, 701]])
    assert charges(np.array([[2, 1, 7]]), words, cap, False)[1][0, 1] == 181
    with pytest.raises(ValueError):
        charges(np.array([[2, 1, 7]]), words, cap)
    with pytest.raises(ValueError):
        charges(np.array([[2, 2, 8]]), words, cap)


@pytest.mark.parametrize("mode", ["capped", "slots"])
def test_winner_repeats_and_reprices(mode):
    words, raw, p = fake()
    original, cost = book("word", mode, words, raw, p)
    assert len(cost) == 9
    for name in RULES:
        choice = {"path": name, "direct": "sample"}
        chosen, small = book("word", mode, words, raw, p, choice)
        assert len(small) == 1
        for i, k in enumerate(methods("word", choice)):
            if k in methods("word"):
                assert np.array_equal(chosen[i], original[methods("word").index(k)])
        assert np.all(chosen[-1, :, 0] <= 2 ** len(words))
    q = measure(p, name, words, mode, chosen[methods("word", choice).index(name)], 184, 3)
    assert len(q) == 6 and sum(c["screen"] for c in q) == 3
    assert sorted([r["round"] for r in q]) == [0, 0, 1, 1, 2, 2]
