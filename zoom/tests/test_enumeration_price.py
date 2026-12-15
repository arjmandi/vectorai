from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from src.enumeration import Request, canonical
from src.enumeration_price import (
    DELTA,
    METHODS,
    MINIMUM,
    NULLS,
    PATH,
    PRICES,
    Parameters,
    Sweep,
    counts,
    curves,
    path_curves,
    path_scores,
    unique,
)
from src.membership import endpoints, solve, vocabulary


def all_sets(size, a=0):
    yield ()
    for i in range(a, size):
        for j in range(i + 1, size + 1):
            for tail in all_sets(size, j):
                yield ((i, j), *tail)


def weight(scores, spans, fee):
    return sum(scores[a, 0] + scores[b - 1, 1] - fee for a, b in spans)


@pytest.mark.parametrize("seed", range(56))
def test_best_nonempty(seed):
    rng = np.random.default_rng(seed)
    n = seed % 7 + 1
    raw = rng.integers(-5, 6, (n, 2 + seed % 2))
    if seed % 4 < 2:
        raw = raw + rng.normal(size=raw.shape)
    scores = endpoints(raw)
    choices = list(all_sets(n))[1:]
    values = np.array([weight(scores, t, 0) for t in choices])
    cardinality = np.array(list(map(len, choices)))
    score, pos, addr = path_scores(scores)
    assert pos[0] == 0 and pos[-1] == len(addr)
    for j, fee in enumerate(PATH):
        best = (values - fee * cardinality).max()
        spans = tuple(map(tuple, addr[pos[j] : pos[j + 1]]))
        assert spans in choices
        assert score[j] == pytest.approx(best, abs=1e-10)
        assert weight(scores, spans, fee) == pytest.approx(best, abs=1e-10)


def test_ties_and_cost():
    x = Request(("Where",), ("One", "two", "three"))
    p = Parameters("path")
    z = np.zeros((3, 2))
    assert p.decide(x, z, DELTA) == {
        "strict": (),
        "center": (),
        "wide": ((0, 1), (1, 2), (2, 3)),
    }
    assert replace(p, fee=1, bonus=-2).decide(x, z)["center"] == ((0, 1),)
    z[-1, 1] = 1.0
    assert replace(p, fee=1, bonus=-1).decide(x, z)["center"] == ((0, 3),)


def test_duplicates():
    x = Request(("who?",), ("The", "fox", "FOX!", "an", "the", "fox"))
    spans = [(4, 6), (0, 2), (2, 3), (3, 4), (0, 1), (1, 2), (3, 6)]
    assert unique(x, spans) == ((0, 1), (0, 2))
    assert counts(set(), set()) == (1, 1, 1)
    assert counts({""}, set()) == (0, 1, 0)
    assert counts({""}, {""}) == (1, 1, 1)
    assert counts({"fox"}, {"fox", ""}) == (1, 2, 0)


@pytest.mark.parametrize("seed", range(15))
def test_curves(seed):
    rng = np.random.default_rng(seed + 500)
    n = seed + 1
    req = Request(("Q",), tuple(rng.choice(["is", "a", "lion", ",", "is?", "A", "lion the"], n)))
    scores = endpoints(rng.normal(size=(n, 2 + seed % 2)))
    if seed in (2, 3):
        scores[:] = -30
    gold = [set(), {""}, {"lion"}, {"lion", "is"}][seed % 4]
    state = solve(scores, vocabulary(req.words), MINIMUM, min(NULLS))
    table = curves(state, req, gold)
    for m, method in enumerate(METHODS):
        for h, null in enumerate(NULLS):
            plan = state.plan(method, null)
            for i, price in enumerate(PRICES):
                spans = state.spans[plan.choose(price)]
                assert tuple(table[m, h, i]) == counts(gold, canonical(req, spans))
    arr = path_curves(scores, req, gold)
    for a, b in product((0, 12, 24), repeat=2):
        spans = Parameters("path", fee=PATH[a], bonus=PATH[b]).decide(req, scores)["center"]
        assert tuple(arr[a, b]) == counts(gold, canonical(req, spans))


@pytest.mark.parametrize("cols", [2, 3])
def test_sweep_replay(cols):
    rng = np.random.default_rng(cols)
    examples = []
    sweep = Sweep()
    for words, gold in [
        (("Mary", "a", "fox", "the", "Mary!"), {"mary", "fox"}),
        ((".",), set()),
        (("a", "the", "Air", "Air", "Air"), {""}),
    ]:
        req = Request(("Q",), words)
        raw = rng.normal(size=(len(words), cols)).astype("f")
        sweep.add(req, raw, gold)
        examples.append((req, raw, gold))
    assert sweep.true == 4 and sweep.n == 3
    settings = list(sweep.options())
    assert len(set(q for q, _ in settings)) == 3550 + (cols == 3)
    for p, triplet in settings:
        total = np.zeros(3, dtype=np.int64)
        for x, raw, g in examples:
            spans = p.decide(x, raw)["center"]
            total += counts(g, canonical(x, spans))
        assert tuple(total) == tuple(triplet), p


@pytest.mark.parametrize("seed", range(5))
def test_secure_nesting(seed):
    rng = np.random.default_rng(seed)
    words = ("North", "a", "north", "South", ".", "south", "West")
    req = Request(("Q",), words)
    for p in (0.15, 0.75):
        for m in METHODS:
            raw = rng.normal(size=(len(words), 2 + seed % 2))
            param = Parameters(m, price=p, null=NULLS[seed])
            reply = param.decide(req, raw, DELTA)
            assert set(reply["strict"]) <= set(reply["center"]) <= set(reply["wide"])
            assert param.level("wide") >= 0.025


def test_rejections():
    req = Request(("Q",), ("a",))
    with pytest.raises(ValueError):
        unique(req, [(0, 2)])
    with pytest.raises(ValueError):
        Parameters("broken")
    with pytest.raises(ValueError):
        Parameters("argmax").decide(req, np.zeros((1, 2)))
    s = Sweep()
    s.add(req, np.zeros((1, 2)), set())
    with pytest.raises(ValueError):
        s.add(req, np.zeros((1, 3)), set())
    with pytest.raises(ValueError):
        s.add(req, np.zeros((2, 2)), set())
    for bad in [np.zeros((1, 3)), np.zeros((0, 2)), np.full((1, 2), np.nan)]:
        with pytest.raises(ValueError):
            path_scores(bad)
    for fees in ([], [np.inf], [[1]]):
        with pytest.raises(ValueError):
            path_scores(np.zeros((1, 2)), fees)


def test_rank():
    from src.enumeration_price import Option, choose, options

    req = Request(("Q",), ("Mary", "a", "cat"))
    s = Sweep()
    s.add(req, np.zeros((3, 3)), set())
    pick = choose(options("bio", 1, s))
    assert pick.whole == 1
    assert Option.parse({k: str(v) for k, v in pick.row().items()}) == pick
    with pytest.raises(ValueError):
        Option.parse({**pick.row(), "f1": 0.123456})
    with pytest.raises(ValueError):
        replace(pick, target=0)
    h = Option("bio", 2, Parameters("any"), 51, 112, 3, 127, 100, 8)
    for worse in [
        replace(h, returned=113, whole=4),
        replace(h, whole=2, epoch=1),
        replace(h, epoch=3, index=2),
        replace(h, param=replace(h.param, null=0.5), index=0),
        replace(h, param=replace(h.param, price=0.75), index=0),
        replace(h, param=replace(h.param, temperature=1.5), index=0),
        replace(h, param=replace(h.param, fee=1.0), index=0),
        replace(h, index=9),
    ]:
        assert choose([worse, h]) is h
    assert choose([replace(h, arm="ends"), h]).arm == "ends"
    # Same floating ratio, different ordering in exact arithmetic.
    a = replace(h, returned=2**59, whole=5)
    b = replace(a, returned=2**59 - 1, whole=4)
    assert a.row()["f1"] == b.row()["f1"] and choose([a, b]) is b
