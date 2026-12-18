from types import SimpleNamespace

import numpy as np
import pytest

from src.freesia import GAP
from src.lantana import (
    Display,
    all_text,
    catalogue,
    pieces,
    positions,
    receipt,
    relative,
    samples,
    unpack,
)
from src.lilac import Input
from src.myrtle_data import Panel, encode


class Tokenize:
    def encode(self, text, q):
        return SimpleNamespace(ids=[1, *text.encode(), 2, *q.encode(), 2])

    def encode_batch(self, items):
        return [self.encode(t, q) for t, q in items]


def test_empty_adjacent_and_hidden():
    d = Display((" One.", "No.", "Yes.  "), ("\t", "\n  "))
    assert d.render(0) == ""
    assert d.render(3) == " One.\tNo."
    assert d.render(5) == " One." + GAP + "Yes.  "
    assert d.render(7) == " One.\tNo.\n  Yes.  "
    assert d.restrict((0, 2)) == Display((" One.", "Yes.  "), (GAP,))
    assert d.restrict(()) == Display((), ())
    with pytest.raises(ValueError):
        d.restrict((2, 0))
    with pytest.raises(ValueError):
        d.render(8)


def test_earlier_observations_cannot_see_gap_contents():
    short = Display(("外です。", "Never enough."), (GAP,))
    for n in range(1, 9):
        t = ("外です。", *("hidden",) * n, "Never enough.")
        d = Display(t, ("\n",) * (len(t) - 1))
        m = 1 | (1 << (len(t) - 1))
        assert d.restrict(positions(m)) == short
        assert [d.render(c) for c in relative(m)] == [short.render(i) for i in range(4)]


def test_relabeling_exact():
    for m in range(350):
        s = relative(m)
        assert s.tolist() == [i for i in range(m + 1) if i & m == i]
        assert list(positions(m)) == [k for k in range(10) if m & (1 << k)]


def test_blocks_reject_oversize_and_gaps():
    assert list(pieces(np.array([0, 2, 4, 12, 16, 24]), 8)) == [(0, 2), (2, 3), (3, 4), (4, 5)]
    for p in ([0, 8, 7], [0, 9, 10], [1, 3], [0, 3, 3]):
        with pytest.raises(ValueError):
            list(pieces(np.array(p), 8))


def test_pairs_and_duplicate_requests():
    r = Input("  She did not leave. \n She waited.   He left. ", "Did she leave?")
    rows = [r, r, Input("He is away.", r.question)]
    d, codes = unpack(r)
    assert d.size == 8
    assert all_text(d, codes)[-1] == r.passage
    t = Tokenize()
    base = Panel(**encode(t, rows))
    info = catalogue(rows)
    p, ix = samples(t, rows, info, base, 0, 3)
    assert len(p.length) == 18
    assert (ix[1] - ix[0] == 8).all() and (ix[0, 1:] == 7).all()
    assert p.length[0] == p.length[8]
    r = receipt(p, ix, 0, 3)
    assert r["tokens"] == len(p.ids) and r["padded"] >= len(p.ids)
    base.ids[0] = 27
    with pytest.raises(ValueError):
        samples(t, rows, info, base, 0, 3)
