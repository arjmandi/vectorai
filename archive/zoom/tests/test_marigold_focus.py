from collections import Counter
from itertools import chain
from types import SimpleNamespace

import numpy as np

from src.azalea_scope import Guard
from src.guten import Shelf
from src.marigold import coefficients, response
from src.marigold_features import Source
from src.marigold_focus import Layout, weights
from src.marigold_menu import FAMILIES, paths
from src.peony import Graph


def test_each_length_rule_and_every_legal_substring_with_aliases():
    rng = np.random.default_rng(591)
    shelf = Shelf.build(["No rain fell. And a a b c a d. A b a.", "b b b c. X a b c."])
    src = Source.make(shelf, lambda t: t.lower().replace(".", "").split())
    guard = Guard.from_shelf(shelf)
    g = Graph.make(
        [
            (((0, 3),), ((0, 10),), ((0, 21),)),
            (((6, 9),), ((4, 18),), ((2, 21),)),
            ((), ((12, 15),), ((10, 20),)),
        ]
    )
    row = SimpleNamespace(terms=["a", "a", "a", "b", "b", "c", "rain"], query={"c", "a"})
    ranks = np.array([1, 2, 3, 1, 2, 1, 1])
    table = {k: row.terms.index(k) for k in row.terms}
    layout = Layout.make(g, shelf.ptr, guard, src, row)
    for _ in range(5):
        h = rng.random((len(ranks), 2, 17))
        h /= h.sum(2, keepdims=True)
        p = rng.random(len(h))
        loc, s, n, _ = layout.solve(ranks, p, h)
        assert n > 0
        layout.audit(loc)
        for k, runs in enumerate(chain.from_iterable(g.levels)):
            best = np.full(9, -1.0)
            place = np.zeros((9, 2), "i")
            for x, y in runs:
                for _, start, end, _ in shelf.window(x, y):
                    for i in range(start, end):
                        for j in range(i + 1, min(end, i + 48) + 1):
                            if guard.close(i, j) != (i, j):
                                continue
                            bag = Counter(chain.from_iterable(src.words[i:j]))
                            scores = []
                            for metric in range(2):
                                t = Counter(
                                    {
                                        w: n
                                        for w, n in bag.items()
                                        if not metric or w not in row.query
                                    }
                                )
                                m = t.total()
                                a = np.arange(1, 18)
                                vals = np.zeros(4)
                                for term, ct in t.items():
                                    for step in range(min(ct, row.terms.count(term))):
                                        v = table[term] + step
                                        w = h[v, metric]
                                        vals += (
                                            2
                                            * p[v]
                                            * np.array(
                                                [
                                                    1 / (m + (13 if metric else 20)),
                                                    1 / (m + w @ a),
                                                    w @ response(a) @ coefficients(m),
                                                    np.sum(w / (a + m)),
                                                ]
                                            )
                                        )
                                scores.append(vals)
                            u, v = scores
                            yfit = (u + v) * 0.5
                            r = np.array(
                                [
                                    u[2],
                                    yfit[2],
                                    v[2],
                                    u[3],
                                    yfit[3],
                                    v[3],
                                    yfit[0],
                                    yfit[1],
                                    yfit[2] if guard.close(i, j, True) == (i, j) else -2.0,
                                ]
                            )
                            win = (r > best + 1e-11) | (
                                (np.abs(r - best) < 1e-11) & (j - i > place[:, 1] - place[:, 0])
                            )
                            best[win] = r[win]
                            place[win] = [i, j]
            np.testing.assert_array_equal(loc[k], place)
            np.testing.assert_allclose(s[k], best.clip(min=0), atol=1e-10)


def test_laws_agree_relative_to_certificate_with_missing_event():
    rng = np.random.default_rng(85)
    h = rng.random((15, 2, 54))
    h /= h.sum(-1, keepdims=True)
    p = rng.random(15)
    p[3] = 0
    w, cap = weights(p, h, 64)
    assert w.shape == (15, 2, 65, 4) and not w[3].any()
    assert (np.abs(w[..., 2] - w[..., 3]) <= cap * w[..., 3] + 1e-14).all()


def test_dynamic_source_routes_keep_every_previous_word():
    a, b, c = ((0, 1),), ((1, 2),), ((0, 2),)
    g = Graph.make([(a, a, c), (b, b, b)])
    y = np.zeros((sum(g.widths), FAMILIES))
    y[0] = 1
    y[3] = 4
    idx = paths(g, y, np.array([[0, 1]]), np.array([2**30]))
    assert idx.shape == (FAMILIES, 10, 3)
    assert np.array_equal(idx[0, 0], [1, 1, 0]) and idx[0, 1, 0] == 0
