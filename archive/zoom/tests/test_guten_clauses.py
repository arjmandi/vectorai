from string import ascii_lowercase

import numpy as np
import pytest

from src.guten import Shelf
from src.guten_clauses import CAP, all_cells, breaks, describe, inputs, punctuation
from src.guten_features import prep
from tests.test_guten_features import inputs as candidate


def book():
    rng = np.random.default_rng(42)
    terms = ascii_lowercase.split() + ["garden", "ship", "lost", "town", "quick", "fly", "door"]
    pages = []
    for _ in range(16):
        k = 140
        text = " ".join(
            str(x) + str(y)
            for x, y in zip(
                rng.choice(terms, k), rng.choice([""] * 8 + [";", "?!", ",", "."], k), strict=True
            )
        )
        pages.append(text)
    return Shelf.build(pages)


def test_punctuation():
    for word, z in (("The", 0), ("Bob,", 1), ("no:", 2), ("time?”", 3), ("”,", 1)):
        assert punctuation(word) == z
    s = Shelf.build(["A thin case.", "One shark, two fish!", "How short? Too short."])
    assert np.array_equal(breaks(s), [4, 0, 0, 4, 0, 1, 0, 4, 0, 3, 0, 4])


def test_library_is_complete():
    s = book()
    tab, terms = inputs(s)
    offsets = breaks(s)
    assert tab.bytes >= tab.spans.nbytes
    for i in range(len(s.left)):
        j = s.parent[i]
        points = np.flatnonzero(offsets[s.ptr[j] : s.ptr[j + 1] + 1]) + s.ptr[j]
        combos = {
            (a, b)
            for a in points
            for b in points
            if a < b <= a + CAP and s.left[i] <= (a + b - 1) / 2 < s.right[i]
        }
        combos.add((s.left[i], s.right[i]))
        t = tab.spans[tab.ptr[i] : tab.ptr[i + 1]]
        assert len(t) == len(combos) and sorted(combos) == [tuple(p) for p in t]
    assert sum(len(t) for t in terms.postings.values()) == s.n


@pytest.mark.parametrize("kind", ["syntax", "reply", "blind"])
def test_query_uses_only_request(kind):
    shelf = book()
    data = candidate()
    lib, d = inputs(shelf)
    questions = ["What did they see at town?", "Lost garden or ship?", "Why the quick door?"]
    g, h = all_cells((3, 4))
    a = describe(lib, d, questions, data, g, h, kind)
    for i in range(len(questions)):
        ids = np.flatnonzero(g == i)
        level = prep(data, "read", 4)
        one = describe(lib, d, questions, level, g[ids], h[ids], kind)
        subset = np.isin(a.groups, ids)
        assert np.array_equal(a.x[subset], one.x) and one.names == a.names
        assert np.array_equal(a.spans[subset], one.spans)
    assert ("answer_inside" in a.names) == (kind != "syntax")
    assert ("peak_inside" in a.names) == (kind != "blind")
    rng = np.random.default_rng(35)
    z = a.probability(rng.normal(size=len(a.x)))
    assert np.allclose(np.bincount(a.groups, weights=z), 1.0)
    j, r, v, m = a.short(z, 10)
    assert np.allclose(np.bincount(r, weights=v), 1.0)
    assert np.allclose(m, np.bincount(r, weights=z[j]))
    assert np.array_equal(np.bincount(r), np.minimum(10, a.sizes))
    for k in range(len(a.sizes)):
        expected = np.sort(z[a.groups == k])[::-1][:10]
        assert np.array_equal(expected, z[j[r == k]])


def test_center_query_before_reply():
    shelf = book()
    lib, d = inputs(shelf)
    data = candidate()
    t = prep(data, "initial")
    v = describe(lib, d, ["", "?", "and"], t, *all_cells((3, 2)), "syntax")
    assert not v.x[:, v.names.index("words")].any()
    assert "answer_inside" not in v.names


def test_monolithic_passage():
    shelf = Shelf.build([" ".join(["word"] * 410)])
    lib, _ = inputs(shelf)
    assert np.array_equal(lib.spans, np.column_stack([shelf.left, shelf.right]))
