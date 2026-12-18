from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from src.dill import CAPS, MAX, Source, direct_paths, law
from src.guten import Shelf
from src.native import extension


def test_conditional_path_distribution_matches_explicitly():
    rng = np.random.default_rng(550)
    for _ in range(25):
        a, b = rng.random((5, 6)) < 0.32, rng.random((6, 7)) < 0.33
        a[0, 0] = b[0, 0] = True
        a[4, :] = False
        texts = [tuple(range(j % 5)) for j in range(18)]
        docs, weights, alive = law((a, b), texts)
        assert not alive[4]
        for j in range(len(texts)):
            direct = direct_paths((a, b), texts, j)
            np.testing.assert_allclose(weights[j, :, -1], [direct.get(z, 0) for z in docs])
            assert weights[j, docs.index(texts[j]), 0] == 1
            np.testing.assert_allclose(weights[j, :, 3], 0.2)


def test_native_matches_all_legal_substrings_with_repeated_and_deleted_words():
    rng = np.random.default_rng(94)
    for _ in range(13):
        tokens = [rng.integers(0, 7, size=rng.integers(0, 3)).tolist() for i in range(26)]
        docs = [rng.integers(0, 7, size=n).tolist() for n in (0, 1, 1, 6, 9, 10)]
        q = [0, 0, 2, 6]
        rarity = np.arange(1.0, 8.0)
        edge = rng.integers(0, 3, size=(26, 2), dtype="i")
        wins = np.array([[0, 25, 0, 12], [0, 40, 12, 26]])
        prob = rng.random((1, len(docs), 6))
        prob /= prob.sum(axis=1, keepdims=True)
        loc, score = extension("dill").search(tokens, q, rarity, wins, edge, docs, prob)
        for g in (0, 1):
            best = np.full(MAX, -np.inf)
            spans = np.zeros((MAX, 2), "i")
            x = Counter(q)
            for _, p, a, b in wins:
                for i in range(a, b):
                    for j in range(i + 1, b + 1):
                        if edge[i, 0] <= g or edge[j - 1, 1] <= g:
                            continue
                        y = Counter(w for row in tokens[i:j] for w in row)
                        z = y & x
                        u = 2 / max(1, y.total() + len(q))
                        lo, hi = p + i - a, p + j - a
                        values = [
                            v if j - i <= k else -np.inf
                            for v in (
                                -lo,
                                j - i,
                                u * z.total(),
                                u * sum(rarity[t] * c for t, c in z.items()),
                            )
                            for k in CAPS
                        ]
                        val = np.zeros((6, 2))
                        for h, d in enumerate(docs):
                            for c, ban in enumerate([(), q]):
                                t = Counter(w for w in y.elements() if w not in ban)
                                r = Counter(w for w in d if w not in ban)
                                val[:, c] += (
                                    prob[0, h] * 2 * (t & r).total() / max(1, t.total() + r.total())
                                )
                        values.extend(val.ravel())
                        for k, v in enumerate(values):
                            if np.isfinite(v) and (
                                v > best[k] + 1e-11
                                or (abs(v - best[k]) < 1e-11 and j - i > spans[k, 1] - spans[k, 0])
                            ):
                                best[k] = v
                                spans[k] = [lo, hi]
            best[~np.isfinite(best)] = 0
            np.testing.assert_allclose(score[0, g], best, atol=1e-10)
            np.testing.assert_array_equal(loc[0, g], spans)


def test_no_bridge_over_chunk_or_missing_negation():
    src = Source.make(Shelf.build(["No answer", "was given. Next."]), str.split)
    case = SimpleNamespace(graph=SimpleNamespace(levels=((((0, 5),),),), widths=(1,)))
    loc, _ = src.solve(case, (), [("answer", "was")], np.ones((1, 1, 6)))
    src.confirm(case, loc)
    assert np.all(loc[0, :, 0] == 4) and np.all(loc[0, :, 1] == 5)
    empty = SimpleNamespace(graph=SimpleNamespace(levels=(((),),), widths=(1,)))
    z, _ = src.solve(empty, (), [()], np.ones((1, 1, 6)))
    src.confirm(empty, z)
    assert not z.any()


def test_input_rejection():
    with pytest.raises(ValueError):
        extension("dill").search(
            [[7]], [], [1.0], [[0, 0, 0, 1]], [[2, 2]], [[0]], np.ones((1, 1, 6))
        )
