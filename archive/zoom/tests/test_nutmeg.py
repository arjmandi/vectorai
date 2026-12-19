from types import SimpleNamespace

import numpy as np

from src.caraway_scope import boundaries
from src.nutmeg import FIELDS, RULES, Structure, merged


def page(words, intervals, ids=None):
    w = words.split()
    ids = np.arange(len(w)) if ids is None else np.asarray(ids)
    cs = np.array(intervals, "i").reshape(-1, 3)
    a, b = ids.searchsorted(cs[:, :2]).T
    return SimpleNamespace(w=w, ids=ids, cs=cs, a=a, b=b, bits=boundaries(w, ids))


def test_unrelated_rows():
    p = page("Top only once Alpha same same Last", [(0, 7, 1), (0, 3, 0), (3, 6, 0), (6, 7, 0)])
    g = Structure.make(p)
    cue, wide, top, blocks, original, safe, top_safe = g.guards
    assert cue.close(4, 5) == blocks.close(4, 5) == safe.close(4, 5) == (4, 5)
    assert wide.close(4, 5) == top.close(4, 5) == top_safe.close(4, 5) == (0, 7)
    assert original.close(1, 2) == safe.close(1, 2) == (0, 3)
    v = g.counts(p)
    assert v[RULES.index("conservative"), FIELDS.index("hard_released")] == 0
    z = merged([v, v])
    assert z[1, FIELDS.index("longest")] == 7 and z[1, FIELDS.index("words")] == 14


def test_true_negation_never_licenses_a_new_cut():
    for words in (
        "Alpha not blue Last",
        "Alpha denied blue Last",
        "Alpha without blue Last",
        "Alpha ineligible blue Last",
        "Alpha can ' t Last",
        "Alpha don ’t end Last",
    ):
        p = page(words, [(0, 1, 1), (1, 3, 1), (3, len(words.split()), 1)])
        g = Structure.make(p)
        for k in ("wide", "conservative", "top_safe"):
            assert g.guards[RULES.index(k)].close(0, 1) == (0, len(p.w))
        assert not g.edges[g.bonds].any()


def test_source_word_splitting_and_empty_rows():
    p = page(
        "only One same same row Row",
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 5, 1)],
        [0, 2, 3, 3, 4, 4],
    )
    g = Structure.make(p)
    for guard in g.guards:
        assert not guard.valid[3] and not guard.valid[5]
        for j in range(len(p.w)):
            a, b = guard.close(j, j + 1)
            assert a <= j and b > j and guard.valid[a] and guard.valid[b]
    assert g.counts(p)[0, FIELDS.index("candidates")] == 3


def test_limits_at_atomic_widths():
    p = page("only here " + "word " * 240, [(0, 2, 1), (2, 242, 1)])
    q = Structure.make(p)
    v = q.counts(p)
    assert v[1, -1] == 242 and v[5, -3] == 0
    assert len(Structure.make(page("example", [])).guards) == 7
