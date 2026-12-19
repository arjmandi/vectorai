from itertools import product

import numpy as np
import pytest

from src.checklist_cuad import describe
from src.checklist_cuad import features as block_features
from src.checklist_grade import FOCUS, aggregate, grade, resample, upper
from src.checklist_multi import features
from src.checklists import Cells, Request, Truth
from src.elastic import valid, weight
from src.retain import OTHER, compare_one
from src.transfer_display import NAMES, RULES, all_views, shorten


def test_cells():
    c = Cells(" a\tbc   d\n efg hi ", 2)
    assert c.parts == ("a\tbc", "d\n efg", "hi")
    assert c.interval(0, 1) is None
    assert c.interval(1, 5) == (0, 1)
    assert c.interval(5, 8) is None
    assert c.interval(4, 9) == (0, 2)
    assert c.interval(1, 17) == (0, 3)
    assert c.interval(8, 12) == (1, 2)
    assert c.interval(11, 16) == (1, 3)
    with pytest.raises(ValueError):
        c.interval(-1, 4)
    with pytest.raises(ValueError):
        c.interval(8, 8)
    with pytest.raises(ValueError):
        Cells("   ")


@pytest.mark.parametrize("seed", range(80))
def test_character_membership(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(10, 100)
    s = "".join(rng.choice(list(" \n\tαé0123"), n))
    width = rng.integers(1, 5)
    parts = Cells(s, width)
    ptr = []
    word = -1
    for i, t in enumerate(s):
        if not t.isspace() and (i == 0 or s[i - 1].isspace()):
            word += 1
        ptr.append(None if t.isspace() else word // width)
    for _ in range(50):
        a = rng.integers(n)
        b = rng.integers(a + 1, n + 1)
        marked = {v for v in ptr[a:b] if v is not None}
        assert parts.interval(a, b) == ((min(marked), max(marked) + 1) if marked else None)


def test_no_partial_credit():
    truth = Truth((((0, 2), (3, 5)), ((0, 1),), ()))
    z = np.zeros((3, 5, 3), bool)
    z[:, 1, 0] = z[:, 3, 0] = True
    z[1:, 0, 0] = z[2, 4, 0] = True
    z[2, 0, 1:] = True
    assert np.array_equal(truth.hits(z), [[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    assert np.array_equal(truth.marked(5).sum(0), [4, 1, 0])
    with pytest.raises(ValueError):
        truth.marked(4)


@pytest.mark.parametrize("seed", range(70))
def test_legacy(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(4, 16)
    p = rng.random((n, rng.integers(1, 7))).clip(1e-7, 0.999)
    c = rng.integers(1, 140, n).astype("i")
    got, _ = all_views(p, c, [48, 112, 224])
    assert tuple(got) == NAMES
    for key, mask, _ in compare_one(p, c, RULES, OTHER[:4]):
        assert np.array_equal(got[key], mask)


@pytest.mark.parametrize("seed", range(85))
def test_exact_reduction(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(26, 70)
    p = rng.random((n, rng.integers(1, 6))).clip(0.01, 0.99) * 0.04
    c = np.full(n, 8, "i")
    c[-1] = int(rng.integers(1, 9))
    cap = [8, 16, 24]
    part = shorten(p, c, 96)
    assert np.allclose(part.w.sum(0), weight(p).sum(0))
    assert len(part.cost) <= 14
    slow, bill = all_views(p, c, cap)
    fast, other = all_views(p, c, cap, cells=True)
    assert np.array_equal(bill, other)
    for k in slow:
        assert np.array_equal(fast[k], slow[k]), k


@pytest.mark.parametrize("seed", range(50))
def test_pooled_bounds(seed):
    rng = np.random.default_rng(seed)
    p = rng.random((10, 5)).clip(1e-6, 0.99)
    c = np.full(10, 8, "i")
    c[-1] = int(rng.integers(1, 9))
    key = Truth((((0, 2),), ((9, 10), (6, 8)), (), ((2, 3),), ()))
    sets, b = all_views(p, c, [8, 16, 24])
    results = grade(c, key, sets, b, (8, 16, 24))
    for k in NAMES:
        valid(sets[k], c, b, np.array([32, 64, 96])[:, None])
    for r in results:
        assert r["views"] <= r["flexible_upper"]
        assert r["hits"] + r["empty"] + r["failed"] == 3
        assert r["first"] <= r["hits"] <= r["touched"]
        assert r["total_words"] <= b.sum()
        assert r["new_views"] - r["lost_views"] == r["views"] - results[0]["views"]
    total, delta = aggregate([results] * 4, resample(4, seed, 10), True)
    assert len(total) == len(NAMES)
    assert {(d["metric"], d["control"]) for d in delta if d["primary"]} == set(FOCUS)
    assert all(np.isclose(d["low"], d["high"]) for d in delta)


@pytest.mark.parametrize("seed", range(70))
def test_cheapest_bound(seed):
    rng = np.random.default_rng(seed)
    cost = rng.integers(0, 13, 7)
    b = rng.integers(30)
    width = rng.integers(12)
    oracle = max(
        sum(s)
        for s in product((False, True), repeat=len(cost))
        if cost @ s <= b and all(0 < c <= width for t, c in zip(s, cost, strict=True) if t)
    )
    assert upper(cost, b, width) == oracle


def test_question_blind_features():
    req = Request(("one time", "once upon a time", "until he went"), ("how?", "when?"))
    s = np.eye(3)
    q = np.arange(6).reshape(2, 3).astype(float)
    cross = np.arange(6).reshape(3, 2).astype(float)
    x, dense = features(req, s, q, cross)
    a, _ = features(Request(req.parts, req.questions[::-1]), s, q[::-1], cross[:, ::-1])
    assert np.allclose(a[:, ::-1], x)
    assert np.allclose(dense, q.T)
    z, _ = features(req, s, q)
    assert np.array_equal(x[:, :, : z.shape[-1]], z)


def test_no_proposals():
    r = Request(("one", "two", "three"), ("a", "b"), ((), ((0, 2, 1.0), (1, 3, -0.5))))
    features_, seen = block_features(r)
    assert features_.shape == (3, 2, 31)
    assert np.array_equal(seen, [[0, 1], [0, 1], [0, 1]])
    assert np.array_equal(features_[:, 1, 8], [1, 2, 1])
    with pytest.raises(ValueError):
        describe(3, [(3, 4, 5)])
    with pytest.raises(ValueError):
        describe(3, [(1, 2, 1), (2, 3, 2)])
