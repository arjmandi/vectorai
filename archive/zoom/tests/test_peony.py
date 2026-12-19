from itertools import product

import numpy as np
import pytest

from src.peony import Graph, feasible, intersect, whole_best
from src.peony_grade import sealed, widths


def one(*blocks):
    return tuple((2 * j, 2 * j + 1) for j in blocks)


def test_same_words_and_distinct_holes_are_kept():
    a, b, c = one(0), one(1), one(2)
    d = one(0, 1)
    g = Graph.make([(a, d, d), (a, d, d), (b, b, d), (c, a, c)], [1, 1, 1, 0])
    assert g.widths == (3, 3, 2) and len(g.paths) == 2
    assert g.count() == 4
    assert g.restrict(g.all_nodes())[0].tolist() == [True, True, False]
    with pytest.raises(ValueError):
        Graph.make([(a, b, c)])


def test_nonempty_layers_can_have_incompatible_paths():
    a, b = one(1), one(2)
    g = Graph.make([(a, a, a), (b, b, b)])
    y = tuple(np.array(u) for u in ((0.8, 0.2), (0.4, 0.1), (0.6, 0.9)))
    p = tuple(np.array(u) for u in ((1, 0), (1, 0), (1, 1)))
    r = sealed(g, p, y, g.paths[0])
    assert not r["stable"] and r["worst_drop"] == pytest.approx(0.1)
    assert r["worst_drop_all"] == pytest.approx(0.4)
    assert not r["all_peaks"] and r["all_hits"]
    assert r["stable_f1"] == 0 and r["stable_or_primary"] == pytest.approx(1.8)
    assert not feasible(g, intersect(whole_best(y), whole_best(p)))


def test_isolated_early_hit_thwarted_by_nesting():
    a, b = one(1), one(2)
    g = Graph.make([(a, a, a), (b, a, a)])
    x = (np.array([0, 1]), np.array([0]), np.array([0]))
    y = (np.array([0.6, 0.4]), np.array([0.7]), np.array([0.8]))
    r = sealed(g, x, y, g.paths[0])
    assert not r["all_hits"] and not r["stable_all"]
    assert r["nested_hits"] == 0 and r["free_hits"] == 1
    assert widths(g, x, y, [["a", "b"], ["x"], ["y"]], g.paths[0])[0]["conflict"] == 1


def test_dynamic_program_and_dominance_agree_with_enumeration():
    rng = np.random.default_rng(411)
    options = [
        one(*(j for j in range(4) if j in ids))
        for ids in [[], [0], [1], [2], [0, 2], [0, 1], [0, 1, 2]]
    ]
    for _ in range(160):
        rows = [(options[0], options[0], options[6])]
        rows.extend(tuple(options[i] for i in v) for v in rng.integers(0, 7, (8, 3)))
        g = Graph.make(rows)
        x = tuple(np.array([int((0, 1) in node) for node in nodes]) for nodes in g.levels)
        y = tuple(rng.integers(0, 6, n) / 5 for n in g.widths)
        cand = np.array(
            [
                p
                for p in product(*(range(k) for k in g.widths))
                if g.edges[0][p[0], p[1]] and g.edges[1][p[1], p[2]]
            ]
        )
        assert len(cand) == g.count()
        hit, score = [np.column_stack([v[cand[:, h]] for h, v in enumerate(xs)]) for xs in (x, y)]
        mask = hit.sum(1) == hit.sum(1).max()
        drop = np.maximum(0, -np.diff(score, axis=1).min(1))
        p = g.paths[0]
        r = sealed(g, x, y, p)
        assert r["nested_hits"] == hit.sum(1).max()
        assert r["nested_hit_f1"] == pytest.approx(score[mask].sum(1).max())
        assert r["nested_f1"] == pytest.approx(score.sum(1).max())
        assert r["worst_drop"] == pytest.approx(drop.min())
        assert r["stable_f1"] == pytest.approx(score[drop == 0].sum(1).max(initial=0))
        j = np.flatnonzero((cand == p).all(1))[0]
        ok = (hit >= hit[j]).all(1) & (score >= score[j]).all(1)
        assert r["dominates"] == np.any(ok & ((hit > hit[j]) | (score > score[j])).any(1))
        assert r["better_f1_everywhere"] == np.any(ok & (score > score[j]).all(1))
        assert r["better_hit_everywhere"] == np.any(ok & (hit > hit[j]).all(1))
        assert r["strict_both_everywhere"] == np.any(
            (score > score[j]).all(1) & (hit > hit[j]).all(1)
        )
