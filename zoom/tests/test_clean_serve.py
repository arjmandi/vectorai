import json

import numpy as np
import pytest

from src.clause_data import Book
from src.clean_rule import display
from src.clean_serve import additive, payload, small
from src.nonempty_features import describe
from src.nonempty_fit import score
from src.nonempty_reader import cast
from src.obligation import Inputs
from src.opinion_law import blend


@pytest.mark.parametrize("seed", range(28))
def test_flow(seed):
    g = np.random.default_rng(seed)
    n, m = 3, 7
    ptr = np.r_[0, g.integers(1, 11, n).cumsum()]
    length = ptr[-1]
    d = g.integers(1, 6)
    book = Book(
        "unit",
        tuple("s" + str(i) for i in range(d)),
        (),
        tuple(range(n)),
        tuple("a" for _ in range(n)),
        tuple("a " * w for w in g.integers(m, 161, length)),
        ptr,
    )
    shared = Inputs.shared(book, g.normal(size=(2, length, d, 4)))
    lexical = Inputs.external(book, g.normal(size=(length, d)), g.normal(size=(n, d, 3)))
    raw = dict(shared=shared, lexical=lexical)
    f = describe(book, raw)

    def observed():
        h = g.uniform(0.001, 0.9, size=(length, d))
        return dict(
            p=h,
            q=h,
            raw=h,
            score=h,
            prob=h,
            mentioned=g.uniform(0.001, 0.9, (n, d)),
            positive=g.uniform(0.001, 0.9, (n, d)),
            guess=g.integers(0, 3, size=(n, d)),
        )

    inputs = dict(shared=observed(), lexical=observed())
    plan = dict(alpha=0.3, code="cut_55_50")
    start = blend(book, *inputs.values(), **plan)
    spec = dict(
        name="pair_128",
        parameters=dict(offset=0.0, weight=g.normal(size=f.x.shape[1]) * 0.05, edge=[0.2]),
    )
    prob, polarity = small(book, raw, inputs, "one_new", plan, spec)
    s, e = score(f, spec["parameters"])
    x = cast(book, f, s, e, spec["name"], start)
    np.testing.assert_array_equal(
        prob, x["score"] * np.repeat(start["mentioned"], np.diff(ptr), axis=0)
    )
    np.testing.assert_array_equal(
        polarity, np.repeat(np.where(x["positive"] >= 0.5, 1, 2), np.diff(ptr), axis=0)
    )
    z = additive(book, prob)
    np.testing.assert_array_equal(z, display(book, prob)[0])
    rows = json.loads(payload(book, prob, polarity, 0.25, z))
    assert len(rows) == n * d
    for i, topic, strings, chosen, levels in rows:
        k = book.keys.index(topic)
        r = book.rows[i]
        assert set(chosen) == set(np.flatnonzero(prob[r, k] >= 0.25))
        assert set(levels[0]) <= set(levels[1]) <= set(levels[2])
        assert set(t[0] for t in strings) == set(chosen) | set(levels[-1])
        for h, s, a in strings:
            assert s == book.spans[r][h]
            assert a == polarity[r, k][h]
        for j, ids in enumerate(levels):
            assert ids == np.flatnonzero(z[j, r, k]).tolist()
    with pytest.raises(ValueError):
        payload(book, prob, polarity * 0, 0.25, z)
    with pytest.raises(ValueError):
        additive(book, prob - 1.0)
