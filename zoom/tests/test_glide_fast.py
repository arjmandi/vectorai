import numpy as np
import pytest

from src.corroborate import stem
from src.glide_fast import Fast
from src.glide_live import Live
from src.glimpse import prepare
from src.glimpse_live import cut
from src.glimpse_read import SELECTORS, STAGES
from src.landmarks import terms
from src.native import extension


def book(n):
    return prepare(
        [
            "jane brook apples fish 73 returned Straße " + "weekend " * (1 + j) + str(16 + j)
            for j in range(n)
        ],
        lambda d: np.full((len(d.keys), 2), [0.25, 0.04]),
    )


@pytest.mark.parametrize("method", SELECTORS)
@pytest.mark.parametrize("n", (2, 4, 7, 17))
def test_exact(method, n):
    rng = np.random.default_rng(763 * n)
    model = None
    if method in STAGES:
        a, b = STAGES[method]
        model = rng.normal(size=(5, 2, b - a))
    rules = dict(
        zero=[0] * 4, custom=[-1.0, 8.0, -1.0, 0.0], long=[-1, -1, 3, 2], early=[4, 3, 2, 1]
    )
    idx = book(n)
    fast = Fast(idx, method, model, rules)
    old = Live(idx, method, model, rules)
    tests = [
        "",
        " jane  ",
        " ✈️❖ \u2005",
        " ",
        "👀\t\n",
        "a" * 68,
        "\x00TWO\x00fish",
        " apples.7y-yes",
    ]
    for s in [
        "a",
        "jane",
        "BROOK",
        "a.b\u00a0fishes",
        "19-73",
        "17🐡weekend",
        "abcßX",
        "æ",
        "Straße",
    ]:
        for length in (23, 24, 25, 48, 49, 95, 96, 98, 192, 193, 201):
            tests.append("\n\t" + (s + "  \r") * length + ("." if length % 2 else ""))
    for s in tests:
        for task in ("full", *rules):
            y = old.serve(s, task)
            assert fast.serve(s, task) == y
            assert fast.profile(s, task) == y
    cost = fast.engine.costs()
    assert sum(cost[:4]) > 0 and min(cost[4:]) > 0
    fast.engine.forget()
    fast.engine.counters()
    assert sum(fast.engine.costs()) == 0


def test_only_consumed_words_can_be_cached():
    b = book(5)
    seen = []

    def record(w):
        seen.append(w)
        return stem(w)

    r = extension("glide_fast").Service(
        b.length, b.ptr, b.chapter, b.prior, b.data, 0, b.index, record, np.empty(0)
    )
    prompt = "JaNe " * 22 + "Fish.Weekends\t16" + "\u2007 \nYouMustNotReadThis-secret"
    calls = r.serve(prompt, np.zeros(4))
    end = cut(prompt, 0, 0)
    assert end == calls[3] and calls[2] == 0
    assert seen == ["jane", "fish", "weekends", "16"]
    assert len(terms(prompt[:end])) == sum(r.costs()[-2:])
    r.serve(prompt, np.zeros(4))
    assert len(seen) == 4
    r.forget()
    r.serve(prompt, np.full(4, np.inf))
    assert seen[-2:] == ["youmustnotreadthis", "secret"]


def test_collisions_check_spelling():
    def code(w):
        h = 0
        for c in w.encode():
            h = (h * 16777619 ^ c) & 16383
        return h

    target = next(str(k) for k in range(500000) if code(str(k)) == code("jane"))
    idx = book(7)
    prompt = "jane " + target + " jane " + target
    fast = Fast(idx, "history", None, {})
    old = Live(idx, "history", None, {})
    assert fast.serve(prompt, "full") == old.serve(prompt, "full")
    assert fast.engine.costs()[-1] == 4


def test_validation():
    b = book(5)
    with pytest.raises(ValueError):
        Fast(b, "order", np.full((5, 2, 58), np.nan), {})
    r = Fast(b, "history", None, {}).engine
    for bad in (np.zeros(1), np.array([3.0, np.nan, 3.0, 0.0]), np.ones((4, 1)), -np.ones(4)):
        with pytest.raises(ValueError):
            r.serve("jane", bad)
