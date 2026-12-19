import math

import numpy as np
import pytest

from src.guten import Shelf
from src.guten_terms import Dictionary
from src.native import extension
from src.sparse_rank import METHODS, WIDTHS, combine, inputs, panels, rank


def slow(args):
    cores, ends, ptr, loc, w = args
    left = begin = u = 0
    score = np.zeros((6, len(cores)))
    place = np.zeros((6, len(cores)), int)
    for i, stop in enumerate(cores):
        if left == ends[u]:
            begin = left
            u += 1
        posts = [
            v[(v >= begin) & (v < ends[u])]
            for v in (loc[a:b] for a, b in zip(ptr[:-1], ptr[1:], strict=True))
        ]
        values = np.zeros((6, stop - left))
        for x in range(left, stop):
            for hits, a in zip(posts, w, strict=True):
                if not len(hits):
                    continue
                d = int(np.abs(x - hits).min())
                for j, t in enumerate(WIDTHS):
                    ratio = t / (t + d)
                    values[j, x - left] += math.log1p(a * (ratio * ratio))
                    if d <= t:
                        values[j + 3, x - left] += math.log1p(a)
        for j, s in enumerate(values):
            low = high = int(np.argmax(s))
            if j >= 3 or not any(map(len, posts)):
                while high + 1 < len(s) and s[high + 1] == s[low]:
                    high += 1
            place[j, i] = left + (low + high) // 2
            score[j, i] = s[low]
        left = stop
    return score, place


def sample(rng, k):
    n = int(rng.integers(10, 360))
    right = np.unique(np.r_[rng.integers(1, n, size=rng.integers(0, 12)), n]).astype("i4")
    end = np.unique(np.r_[right[rng.random(len(right)) < 0.25], n]).astype("i4")
    posting = [np.unique(rng.integers(0, n, size=rng.integers(1, 15))) for i in range(k)]
    ptr = np.cumsum([0, *map(len, posting)]).astype("i4")
    hits = np.asarray(np.concatenate(posting) if posting else [], "i4")
    w = np.exp(rng.uniform(-1, 8, size=k))
    return right, end, ptr, hits, w


@pytest.mark.parametrize("k", (0, 1, 2, 5, 16))
def test_event_certificate(k):
    native = extension("sparse")
    rng = np.random.default_rng(16 + k)
    for _ in range(25):
        args = sample(rng, k)
        a, b, count = native.peaks(*args, True, True, False)
        x, y, calls = native.peaks(*args, True, True, True)
        np.testing.assert_array_equal(a, x)
        np.testing.assert_array_equal(b, y)
        assert np.all(calls == args[0][-1]) and (count <= calls).all()
        assert count[0] <= 2 * len(args[0]) + len(args[3])
        assert (count[1:] <= len(args[0]) + 2 * len(args[3])).all()
        v, r = slow(args)
        np.testing.assert_allclose(a, v, atol=2e-14)
        np.testing.assert_array_equal(b, r)


def test_ties_boundaries_and_empty_passage():
    args = (
        np.array([88, 118, 200], "i4"),
        np.array([88, 118, 200], "i4"),
        np.array([0, 3], "i4"),
        np.array([22, 67, 118], "i4"),
        np.array([1.0]),
    )
    v, r = slow(args)
    assert r[0, 0] == 22 and r[3, 0] == 22 and r[4, 0] == 43 and r[3, 2] == 124
    assert (r[:, 1] == 102).all() and (v[:, 1] == 0).all()
    a, b, _ = extension("sparse").peaks(*args, True, True, False)
    np.testing.assert_array_equal(b, r)
    np.testing.assert_allclose(a, v)
    for k, x in enumerate(([88, 83, 200], [89, 118, 200], [0, 2], [22, 22, 118], [np.nan])):
        bad = list(args)
        bad[k] = np.asarray(x, dtype=args[k].dtype)
        with pytest.raises(ValueError):
            extension("sparse").peaks(*bad, True, True, False)


def test_unmarked_batch_and_paid_union():
    s = Shelf.build(
        [
            "moss " + (" " + ("tree" if i % 2 else "grass")) * (1 + 11 * i) + " plants."
            for i in range(35)
        ]
    )
    d = Dictionary.build(s)
    questions = ["moss or grass?", "Who is with me?", "when did they plant the trees?"]
    result = inputs(s, d, questions)
    plans, ranks = panels(s, result)
    assert ranks.shape == (3, 14, 20)
    q, j, rev = combine(plans)
    assert len(set(zip(q, j, strict=True))) == len(q)
    for h, k in enumerate(METHODS):
        a = plans[k]
        assert np.array_equal(a["ids"], j[rev[:, h]])
        assert np.all(q[rev[:, h]] == np.arange(3)[:, None])
        assert not any("dense" in u or "reply" in u for u in a)
        for r, v in enumerate(questions):
            alone = rank(s, d, [v], k)
            for name in a:
                np.testing.assert_array_equal(alone[name][0], a[name][r])
