from collections import Counter

import numpy as np
import pytest

from src import tally_data as td
from src.enumeration import Example, Request, intervals


def record(n):
    q = Request(("an", "example"), tuple(str(i) for i in range(n)))
    return Example(str(n), q, tuple([1, 2, 1, 0, 0][i % 5] for i in range(n)))


@pytest.fixture()
def codec(monkeypatch):
    def symbols(w):
        return tuple(ord(c) for c in w)

    monkeypatch.setattr(td, "pieces", symbols)
    monkeypatch.setattr(td, "raw", lambda words: symbols(" ".join(words)))
    return lambda n: td.encode(record(n).x, True, 40, 6)


@pytest.mark.parametrize("n", (1, 2, 4, 8, 10, 12, 25, 35, 111, 450))
def test_positions(codec, n):
    x = codec(n)
    r = record(n)
    assert x.offset == 3 + len("an example")
    for v in x.pieces:
        assert len(v) <= 40
        assert (v[0], v[x.offset - 2], v[x.offset - 1], v[-1]) == (0, 2, 2, 2)
    a = td.batch([x, codec(2), codec(16)], [r, record(2), record(16)])
    assert a.valid[0].sum() == n
    assert a.valid[1].sum() == 2
    assert np.all(a.ids[~a.visible] == 1)
    assert a.counts[0] == len(intervals(r.tags))
    assert np.allclose(a.pooled.sum(1), 1)
    assert (a.pooled[0] > 0).sum() == len(x.pieces)
    assert np.all(a.pooled.max(0) > 0)
    assert np.all((a.pooled > 0).sum(0) == 1)
    for k, item in enumerate((r, record(2), record(16))):
        for j, w in enumerate(item.x.words):
            owner = a.pieces[k, j]
            assert a.pooled[k, owner] > 0
            i = int(a.left[k, j])
            v = int(a.right[k, j])
            assert i // a.ids.shape[1] == v // a.ids.shape[1] == owner
            assert "".join(map(chr, a.ids.ravel()[i : v + 1])) == (" " if j else "") + w
    bare = td.batch([x])
    assert not bare.marked.any() and not bare.counts.any()


def test_input_guard(codec, monkeypatch):
    with pytest.raises(ValueError):
        td.encode(record(9))
    with pytest.raises(ValueError):
        td.encode(Request((), ("no",)))
    with pytest.raises(ValueError):
        td.batch([])
    with pytest.raises(ValueError):
        td.batch([codec(5)], [record(4)])
    with pytest.raises(ValueError):
        td.batch([codec(5)], multiple=0)
    with pytest.raises(ValueError):
        td.batch([codec(5)], multiple=800)
    with pytest.raises(ValueError):
        td.ordering([codec(1)], size=0)
    monkeypatch.setattr(td, "raw", lambda words: ())
    with pytest.raises(ArithmeticError):
        codec(5)


@pytest.mark.parametrize("seed", [None, 200, 30])
def test_jumbled_batches(codec, seed):
    data = [codec(i) for i in [3, 65, 21, 4, 2, 11, 1, 8, 3, 7, 9, 20, 50, 53, 8, 33, 81, 3, 50]]
    g = td.ordering(data, seed, 4)
    assert g == td.ordering(data, seed, 4)
    assert len(g) == 5
    assert Counter(td.flatten(g)) == Counter(range(len(data)))
    for group in g:
        parts = list(td.divide(data, group, 180))
        assert td.flatten(parts) == tuple(group)
        for k in parts:
            a = td.batch([data[i] for i in k])
            assert len(k) == 1 or a.ids.size <= 180
    if seed is None:
        key = [data[i].work()[::-1] for i in td.flatten(g)]
        assert key == sorted(key)
