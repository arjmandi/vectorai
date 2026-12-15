from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

from src.fact_codec import RELATIONS, encode
from src.fact_labels import locate, mask_question, match_triples
from src.fact_queries import Forms
from src.fact_spans import END, LOG, PEAK, START, decision, evaluate, fields, weights


@pytest.mark.parametrize("seed", range(320))
def test_spans(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 9
    sections = []
    for i, k in enumerate(rng.integers(0, 20, n)):
        sections.extend([i] * int(k))
        sections.extend([-1] * (seed % 3))
    lines = np.asarray(sections, "i")
    x = rng.standard_normal((len(lines), 2))
    if seed % 8 == 0:
        x = np.round(x)
    if seed % 9 == 0:
        x[:, 1] *= 1308
    if seed % 11 == 0:
        x.fill(0.0)
    temp = (0.45, 1.0, 2.0)[seed % 3]
    width = (1, 3, 7, 128)[seed % 4]
    fast = evaluate(x, lines, n, width, temp)
    slow = evaluate(x, lines, n, width, temp, True)
    np.testing.assert_allclose(fast, slow, rtol=3e-13, atol=5e-12)
    z = x / temp
    for i in range(n):
        pos = np.flatnonzero(lines == i)
        if not len(pos):
            assert fast[i, 0] == 0 and fast[i, LOG] == -np.inf
            continue
        choices = [
            (z[a, 0] + z[b, 1], int(a), int(b)) for a in pos for b in pos if a <= b < a + width
        ]
        score, a, b = max(choices, key=lambda q: (q[0], -q[1], -q[2]))
        assert (fast[i, PEAK], fast[i, START], fast[i, END]) == (score, a, b)
        assert np.isclose(logsumexp([e[0] for e in choices]), fast[i, LOG], atol=1e-11, rtol=2e-13)
    assert np.isfinite(fields(fast)).all()
    if (lines >= 0).any():
        assert np.isclose(weights(fast[:, LOG]).sum(), 1.0)
        s, j, h = decision(fast)
        assert s == lines[j] == lines[h] and 0 <= h - j < width
    else:
        assert decision(fast) is None


def test_competing_decisions():
    # A weaker individual span can belong to a more probable sentence.
    scores = np.array([[0.25, 0.25], [0.0, 0.0], [0.0, 0.0]])
    z = evaluate(scores, np.array([0, 1, 1]), 2)
    assert decision(z, "peak") == (0, 0, 0)
    assert decision(z, "joint") == (1, 1, 1)


def test_no_crossing_and_empty():
    with pytest.raises(ValueError):
        evaluate(np.ones((3, 2)), np.array([0, -1, 0]), 1)
    with pytest.raises(ValueError):
        evaluate(np.ones((3, 2)), np.array([0, 1, 1]), 1)
    with pytest.raises(ValueError):
        evaluate([[1.0, np.nan]], [0], 1)
    with pytest.raises(ValueError):
        evaluate([[1.0, 1.0]], [0], 1, temperature=0)
    assert decision(evaluate(np.ones((0, 2)), np.zeros(0), 0)) is None


class Split:
    def encode_batch(self, texts, add_special_tokens):
        assert not add_special_tokens
        return [
            SimpleNamespace(ids=[7 for c in t], offsets=[(i, i + 1) for i in range(len(t))])
            for t in texts
        ]


def test_unicode_offsets():
    text = ["a字–é", "ß £9"]
    view = encode("AA", text, tok=Split())
    spans, n, bad, wider = view.labels({"child": [([(0, 1, 4), (1, 0, 1)], 5)]})
    assert (n, bad, wider) == (2, 0, 0)
    assert view.extract(text, *spans[0][1:]) == (0, 1, 4, "字–é")
    assert view.extract(text, *spans[1][1:]) == (1, 0, 1, "ß")
    with pytest.raises(ValueError):
        view.extract(text, spans[0][1], spans[-1][-1])
    clipped = encode("AA", text, limit=8, tok=Split())
    assert clipped.labels({"child": [([(0, 1, 4), (1, 0, 1)], 5)]}) == ([], 0, 2, 0)


def test_label_matching():
    data = {"A": ("Noah and Noa. Noa.", "Noa"), "A short": ("Noa",)}
    assert locate(data["A"], {0}, "Noa") == ((0, 9, 12), (0, 14, 17))
    key = {("A", 0), ("A short", 0)}
    got, bad, unclear = match_triples(
        data, key, [("A", "child", "Noa"), ("Other", "child", "Noa"), ("A", "child", "Eve")]
    )
    assert (bad, unclear) == (1, 1)
    assert got == {("A", "child"): ((0, 9, 12), (0, 14, 17))}


def test_templates():
    q = "When did Kim Jong die?"
    form, titles = mask_question(q, ["Kim", "Kim Jong"])
    assert titles == ("Kim Jong",)
    result = Forms({form: [((2, "father", "date of death"), 6)]}).match(
        q, {"Kim": (), "Kim Jong": ()}
    )
    assert result.count == 2 and result.named == ("Kim Jong",)
    assert result.channels(q, ["Kim", "Kim Jong"]) == ("date of death", "father")
    assert not Forms({}).match(q, {"Kim": ()}).count
    assert all(r in RELATIONS for r in Forms({}).match(q, {}).channels(q, ["Kim"]))
