from types import SimpleNamespace

import numpy as np
from interpreter import Fact
from machine import observations as obs
from stories import Question


def synthetic():
    lines = ["Mary went to the kitchen.", "Bill is not in the garden."] * 40
    questions = [Question("Is Bill in the garden?", i, "no", (i - 1,), 0) for i in (2, 18, 80)]
    tasks = SimpleNamespace(sentences=lambda: lines, questions=lambda: questions)
    vocab = [""] + sorted(set(" ".join(lines).split()))
    return obs.prepare(tasks, {"vocab": vocab, "offsets": np.arange(8)})


def test_tails():
    truth = synthetic()
    for k, a, b, count, exact in obs.suffixes(truth, truth.slots):
        assert np.all(a == b) and np.all(a == count) and np.all(exact)
        assert a[-1] == k and a[0] == 11
    altered = truth.slots.copy()
    altered[-10, 1] = -2
    exact = [item[-1].tolist() for item in obs.suffixes(truth, altered)]
    assert exact == [[True, True, True], [True, True, False], [True, True, False]]
    altered[0, 6] = 1
    assert not list(obs.suffixes(truth, altered))[0][-1][0]


def test_empty():
    truth = synthetic()
    for _, a, b, c, ok in obs.suffixes(truth, np.zeros_like(truth.slots)):
        assert a.min() > 0 and b.sum() == 0 and c.sum() == 0 and not ok.any()


def test_fact_safety():
    t = synthetic()
    assert obs.by_question(t.facts, t).all()
    facts = t.facts.copy()
    facts[-1] = Fact("place", "Bill", "kitchen")
    assert obs.by_question(facts, t)[-1].tolist() == [True, False, True]
    facts[-1] = Fact("place", "Bill", "garden")
    assert obs.by_question(facts, t)[-1].tolist() == [False, False, True]


def test_grade():
    t = synthetic()
    h = np.random.default_rng(998).normal(size=(80, 24))
    a = np.tile([[0, 5, 4, -1, -1], [1, 0, 2, -1, -1]], (40, 1))
    b = a.copy()
    b[-1, 0] = 0
    score = obs.evaluate(h, dict(z=h, fields=a, early=b, prefix=b, slots=t.slots), t)
    assert score["sse"] == 0 and score["facts_correct"] == 80
    assert score["full_strict"] == 3 and score["early_strict"] == 2
    assert score["denial_complete"] == 40 and score["prefix_strict_fixed"] == 1
    assert score["span224_verified"] == 3 and score["span224_long_verified"] == 1
