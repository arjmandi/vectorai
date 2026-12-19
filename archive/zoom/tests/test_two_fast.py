from functools import lru_cache

import numpy as np
import pytest

from src.native import extension
from src.two_fast import choose, resolve, short
from src.two_linear import Linear, cues
from src.two_memory import Vocabulary
from src.twowiki import Problem


@lru_cache(maxsize=1)
def learned():
    m = extension("two_linear")
    corpus = m.Corpus()
    y = [0, 1, 0]
    for _ in range(10):
        corpus.add(["An example.", "The country is France.", "Another case."], 1, 1, [], y)
    assert corpus.size()[0] == 10
    w, losses = corpus.fit(5, 0.1, 90)
    assert losses[-1] < losses[0]
    return Linear(w)


def test_native():
    a = learned()
    v = a.values(["An example.", "The country is France.", "Another case."], (1, 1, []))
    assert v[1] > max(v[0], v[2])
    with pytest.raises(ValueError):
        a.values([], (1, 1, []))
    with pytest.raises(ValueError):
        a.values(["x"], (500, 1, []))
    with pytest.raises(ValueError):
        Linear(np.zeros(4, "f")).values(["x"], (1, 1, []))
    with pytest.raises(ValueError):
        extension("two_linear").Corpus().add(["one"], 2, 1, [], [1, 0])


@pytest.mark.parametrize("seed", range(90))
def test_line_probabilities(seed):
    a = learned()
    rng = np.random.default_rng(seed)
    q = "Where was the director of film Sea Light born?"
    names = ["Sea Light", "Jo River"]
    lines = [
        tuple("x " * int(k) for k in rng.integers(1, 12, size=int(rng.integers(1, 8))))
        for _ in names
    ]
    data = a.coordinates(q, names, lines)
    assert len(data) == sum(map(len, lines)) and np.isfinite(data).all()
    result = choose(q, names, lines, a, None)
    skip = 0
    for t, s in zip(names, lines, strict=True):
        p = data[skip : skip + len(s), 0]
        np.testing.assert_allclose(p.sum(), 1.0, atol=1e-6)
        assert (t, p.argmax()) in result.support
        skip += len(s)


def test_resolution_and_memory():
    q = "Where was the director of film Sea Light born?"
    titles = ("Sea Light", "Jo River", "Extra")
    lines = (("Directed by Jo River.",), ("Actress.", "Born in London."), ("Film.",))
    req = Problem(q, titles, lines)
    assert resolve(q, titles, lines) == (0, 1)
    role = cues(q, titles[:2])[1][0]
    v = Vocabulary.empty()
    v.update("Jo River", lines[1], role, [1])
    out = short(req, learned(), v.entries)
    assert out.margin == np.inf and out.seen == 1 and out.scored == 0
    assert out.support == {("Sea Light", 0), ("Jo River", 1)}
    v.update("Jo River", lines[1], role, [0])
    out = short(req, learned(), v.entries)
    assert np.isfinite(out.margin) and out.seen == 0 and out.scored == 2
    assert not resolve("No titles in this sentence", titles, lines)
    assert not resolve(q, titles, (("Jo River and Extra.",), *lines[1:]))
    other = Problem("Was Sea Light released before Extra?", titles, lines)
    assert resolve(other.question, titles, lines) == (0, 2)
