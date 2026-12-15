import numpy as np
import pytest

from src.finish_lean import batches, pack, padded
from src.finish_segments import Paragraph, show


@pytest.mark.parametrize("seed", range(140))
def test_public_packing_layout(seed):
    g = np.random.default_rng(seed)
    q = g.integers(10, 100, int(g.integers(1, 90))).tolist()
    docs = [
        g.integers(200, 1000, int(g.integers(1, 65))).tolist() for i in range(g.integers(1, 15))
    ]
    limit = int(g.integers(len(q) + 4, 470))
    req = pack(q, docs, 1, 2, limit)
    n = 2 + len(q) + sum(1 + len(s) for s in docs)
    assert req.cut == (n > limit)
    x, m, o = padded([req], 3, 512)
    assert m.sum() == min(limit, n)
    assert x[0, : len(q) + 2].tolist() == [1, *q, 2]
    assert x[0, ~m[0].astype(bool)].tolist() == [3] * (512 - len(req.tokens))
    assert np.all(o[x < 200] == -1)
    assert np.all(o[x >= 200] >= 0)
    for i, d in enumerate(docs):
        s = x[o == i].tolist()
        assert s == d[: len(s)]


def test_cut_exact_boundary():
    assert pack([0], [[3]], 1, 2, 4).tokens == [1, 0, 2, 3]
    assert pack([0], [[3, 4]], 1, 2, 5).tokens == [1, 0, 2, 3, 2]
    assert pack([0], [[3, 4]], 1, 2, 6).tokens == [1, 0, 2, 3, 4, 2]
    assert pack([0], [[3, 4], [8]], 1, 2, 7).tokens == [1, 0, 2, 3, 4, 2, 8]
    with pytest.raises(ValueError):
        padded([pack([0], [[3, 4]], 1, 2, 7)], 0, 5)


def test_histograms():
    parts = list(batches([3, 5, 4, 5, 2], 2))
    assert [p.tolist() for p in parts] == [[4, 0], [2, 1], [3]]


@pytest.mark.parametrize("seed", range(90))
def test_intervals_cover_exactly(seed):
    source = " Dr. Home!   “Yes,” he said. What?  No.   It's gone.  Alice can read.  "
    p = Paragraph.from_text(source)
    assert p.content[0] == "Dr. Home!"
    assert sum(p.words) == len(source.split())
    assert len(p.content) == 6
    g = np.random.default_rng(seed)
    z = g.random(len(p.words)) < g.random()
    ranges = p.intervals(z)
    assert list(np.flatnonzero(z)) == [k for a, b in ranges for k in range(a, b)]
    for a, b in ranges:
        text = p.quote(a, b)
        assert text in source and len(text.split()) == sum(p.words[a:b])
    released = show(p, z)
    assert released.replace("[…]", "").split() == [
        w for k in np.flatnonzero(z) for w in p.content[k].split()
    ]
    assert show(p, [True] * len(z)) == source.strip()
    with pytest.raises(ValueError):
        p.quote(-1, 1)
