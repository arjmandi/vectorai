import json

import numpy as np
import pytest

from src.clause_data import Book
from src.clause_serve import MILESTONES, display, extract, respond
from src.obligation import Inputs, apply, facts
from src.show_evidence import many


@pytest.mark.parametrize("seed", range(19))
def test_isolated_topics(seed):
    g = np.random.default_rng(seed)
    n = 3
    counts = g.integers(1, 20, n)
    spans = tuple(f"Span {i} unless the next condition holds." for i in range(counts.sum()))
    b = Book(
        "live",
        tuple(f"k{i}" for i in range(17)),
        tuple(range(17)),
        tuple(range(n)),
        ("a", "b", "c"),
        spans,
        np.r_[0, counts.cumsum()],
    )
    choose = [2, 0]
    sub = extract(b, choose)
    assert np.array_equal(np.diff(sub.ptr), counts[choose])
    assert sub.spans == spans[b.rows[2]] + spans[b.rows[0]]
    raw = g.normal(size=(len(spans), 17))
    probs = g.normal(size=(n, 17, 3))
    full = Inputs.external(b, raw, probs)
    base, doc = facts(b, full)
    co = dict(w=g.normal(size=doc.shape[-1]), b=0.1)
    p = g.uniform(0.001, 0.8, size=raw.shape)
    data = dict(p=p, q=p + (1 - p) * 0.1, raw=raw, prob=p, guess=full.guess)
    responses = []
    masks = []
    start = 0
    for end in MILESTONES:
        s = raw.copy()
        q = probs.copy()
        s[:, end:] = g.normal(size=s[:, end:].shape) * 100.0
        q[:, end:] = g.normal(size=q[:, end:].shape) * 100.0
        alt = Inputs.external(b, s, q)
        d, u = facts(b, alt)
        assert np.allclose(doc[:, :end], u[:, :end])
        assert np.allclose(apply(doc, co)[:, :end], apply(u, co)[:, :end])
        assert np.array_equal(base[:, :end, 0], d[:, :end, 0])
        x = {k: v.copy() for k, v in data.items()}
        for k in ("p", "q", "prob", "raw"):
            x[k][:, end:] = np.nan
        m = display(b, x, "chain_reverse", start, end)
        masks.append(m)
        responses.extend(json.loads(respond(b, x, m, start)))
        start = end
    masks = np.concatenate(masks, axis=-1)
    assert np.array_equal(many(b, data, "chain_reverse", "word"), masks)
    assert len(responses) == 17 * n
    for i, topic, guess, levels in responses:
        assert guess == data["guess"][i, b.keys.index(topic)]
        for k, level in enumerate(levels):
            assert [j for j, t in level] == list(
                np.flatnonzero(masks[k, b.rows[i], b.keys.index(topic)])
            )
            assert all(t == b.spans[b.rows[i]][j] for j, t in level)
