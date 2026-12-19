import numpy as np

from src.caraway_scope import Scope, boundaries
from src.nutmeg_panel import COUNT, ORDER, groups
from src.nutmeg_place import DIRECT, FOCUS, NAMES
from src.nutmeg_zoom import ADDED, DUPLICATE, omissions
from src.oregano_place import pack


def test_new_menus_preserve_the_old_rows():
    assert len(ADDED) == 940 and len(DUPLICATE) == 376
    assert (ORDER[DUPLICATE] < COUNT).all() and (ORDER[ADDED] >= COUNT).all()
    assert len(set(ORDER)) == len(NAMES)
    direct = np.ones(COUNT + len(ADDED), bool)
    direct[ORDER] = DIRECT
    d = dict(direct=direct, matched=np.ones(COUNT, bool), names=np.arange(len(direct)))
    for v in groups(d).values():
        assert len(v) and ORDER[FOCUS] not in v and len(set(v)) == len(v)


def test_partial_is_distinct_from_omission():
    w = "only one two three four".split()
    g = Scope.make(boundaries(w, np.arange(len(w))))
    runs = pack([[[(0, 1)], [(1, 3)], [(0, 1), (3, 5)]]])
    partial, missing = omissions(runs, g)
    assert partial.all() and missing.tolist() == [[False, True, False]]


def test_all_masks_against_slow_sentence_intersection():
    w = "A only cat . No red blue . Lower".split()
    g = Scope.make(boundaries(w, np.arange(len(w))))
    paths = []
    expect = []
    for mask in range(1 << len(w)):
        keep = np.array([bool(mask & (1 << i)) for i in range(len(w))])
        ix = np.flatnonzero(np.diff(np.r_[False, keep, False])).reshape(-1, 2)
        if len(ix) > 3:
            continue
        paths.append([ix.tolist()] * 3)
        lost = False
        partial = False
        for j in np.flatnonzero(g.blocked):
            t = g.sentence == j
            if (t & keep).any():
                partial |= bool((t & ~keep).any())
                lost |= bool((t & ~keep & g.cue).any())
        expect.append((partial, lost))
    x = pack(paths)
    parts, missing = omissions(x, g)
    assert np.array_equal(np.column_stack([parts[:, 0], missing[:, 0]]), expect)
    assert (missing <= parts).all()
