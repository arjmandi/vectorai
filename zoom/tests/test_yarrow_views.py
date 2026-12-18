from types import SimpleNamespace

import numpy as np
import pytest

from src.azalea_scope import Guard
from src.peony import Graph
from src.yarrow_views import SequenceIndex, curve
from src.yarrow_viewstats import differences


def test_repeated_clusters_and_no_cross_passage_hits():
    s = SimpleNamespace(chunks=["Léa…said ‘no’", "No, never. No, never."], ptr=[0, 2, 6])
    bank = SequenceIndex(s)
    assert bank.matches("le\u0301a said no") == [(0, 2, 0)]
    assert bank.matches("no never") == [(2, 4, 1), (4, 6, 1)]
    assert not bank.matches("no no") and not bank.matches(" - ")
    assert not bank.matches("neverland")


def test_viable_path_distinct_from_menu_and_spans_cannot_bridge_gaps():
    w = Guard.make("Not there. One. Two. Three. Four. Five.".split())
    a, b, c, d = ((0, 2),), ((0, 3),), ((0, 4),), ((6, 7),)
    g = Graph.make([[a, b, c], [d, b, c], [((2, 3), (4, 5)), b, c]])
    ordered = np.array([True, False, False])
    out, p = curve(g, w, [(6, 7, 0)], g.index, 0, ordered)
    assert out[3].tolist() == [True, False, False] and not out[4].any()
    assert p[1, 0] and not p[0].any()
    trace, check = curve(g, w, [(2, 5, 0)], g.index, 0, ordered)
    assert not check.any() and not trace[3].any()
    with pytest.raises(ValueError):
        curve(g, w, [(6, 7, 0)], g.index, 0, np.ones(3, bool))


def test_guard_cost_is_separate_from_plain_width():
    g = Graph.make([[(), ((0, 49),), ((0, 49),)]])
    guard = Guard.make(["Not"] + ["open"] * 47 + ["here."])
    results, hits = curve(g, guard, [(1, 2, 0)], g.index, 0, np.array([True]))
    assert results[1].all() and results[2].tolist() == [False, True, True]
    assert np.array_equal(hits[0], results[2])


def test_count_reduction_keeps_per_width_best_and_pooled_best_separate():
    rng = np.random.default_rng(202612)
    a = rng.integers(0, 31, (7, 14, 3), dtype=np.uint8)
    a[:, 8:12] = a[:, :4]
    w = rng.multinomial(7, np.full(7, 1 / 7), size=30)
    direct = np.ones(14, bool)
    direct[-1] = False
    x, b, leaders, counts = differences(a, w, 13, direct)
    measured = np.einsum("ab,bcd->acd", w, a) * 100 / 210
    assert np.allclose(x[:, :3], measured[:, -1])
    assert np.allclose(b[:, :3], measured[:, :-1].max(1))
    assert np.allclose(b[:, 3], measured[:, :-1].mean(2).max(1))
    assert (b[:, 3] < b[:, :3].mean(1) - 1e-7).any() and max(counts) <= 9
    assert leaders[3] == a[:, :-1].sum((0, 2)).argmax()
