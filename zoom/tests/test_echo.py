from dataclasses import replace

import numpy as np
import pytest

from src.echo import SCHEDULES, Event, best_cutoff, decide, status
from src.fact_queries import Frame
from src.follow import Saved, leaf
from src.follow_query import Query
from src.twowiki import Problem


@pytest.mark.parametrize("seed", range(200))
def test_best_single_threshold_against_exhaustive_search(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 12
    s = rng.integers(0, 6, n) / 5
    a, b = rng.integers(0, 2, (2, n))
    w = rng.integers(0, 20, n).astype(float)
    w[0] = 1.5
    def result(q):
        return float(np.average(np.where(s >= q, a, b), weights=w))
    t, v = best_cutoff(s, a, b, w)
    assert v == pytest.approx(max(map(result, [*s, 2])))
    assert result(t) == pytest.approx(v)


def test_changes():
    base = Problem("Who wrote this?", ("A",), (("Jo wrote a story.",),))
    prior = Saved.from_answer(base, leaf("A", "creator", (0, 0, 2, "Jo")))
    old = Query(Frame(("A",), 1, "creator", "", 0, 0, ""), "leaf", "Q", "known")
    newer = replace(base, question="Who is the writer?")
    new = replace(old, frame=replace(old.frame, left="director"))
    assert status(base, prior, old, old) == "identical"
    assert status(newer, prior, old, old) == "same"
    assert status(newer, prior, old, new) == "change"
    assert status(newer, prior, old, replace(new, operation="unknown")) == "unresolved"
    assert status(replace(newer, sentences=(("Pat edited this.",),)), prior, old, new) == "absent"
    other = leaf("A", "creator", (0, 0, 2, "No"))
    assert status(newer, replace(prior, reply=other), old, old) == "absent"
    answer = Event(("fresh",), ("projection",), "change")
    assert answer.choose(prior, "compose", {}) == ("project", ("projection",))
    assert answer.choose(prior, "without_facts", {}) == ("fresh", ("fresh",))


@pytest.mark.parametrize("rule", SCHEDULES)
@pytest.mark.parametrize("state", ["absent", "same", "identical", "unresolved", "change"])
@pytest.mark.parametrize("hit", [True, False])
def test_switches(rule, state, hit):
    info = dict(character=0.85, bge=0.0, quora=0.50)
    action = decide(rule, state, hit, info)
    if state == "absent" or rule == "fresh":
        assert action == "fresh"
    elif rule == "compose":
        assert (action == "copy") == (state != "change")
    elif rule in ("quora", "character"):
        assert action == "copy"
    elif rule == "bge":
        assert action != "copy"
    if not hit:
        assert action != "project"


@pytest.mark.parametrize("k", ["null", "mismatch", "zero", "neginf"])
def test_inputs(k):
    s = [0.5, 0.4]
    y = [1, 0]
    with pytest.raises(ValueError):
        best_cutoff(
            s if k != "null" else [],
            y if k != "mismatch" else y[:1],
            y,
            [0, 0] if k == "zero" else ([1, -np.inf] if k == "neginf" else [1, 1]),
        )
