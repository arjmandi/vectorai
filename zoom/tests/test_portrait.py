from itertools import combinations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from experiments.portrait_write import compile_volume, positions
from src.landmarks import Dictionary
from src.portrait import METHODS, Chapter, affinity, rival_table
from src.story_text import Edition


def tiny():
    x = np.array([[1, 0, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]], float)
    size = np.array([9, 11, 4, 12, 10])
    pair = np.array([[1, 0, 4], [0.7, 1.0, 2], [0.4, 1, 0], [0, 0.1, 0.4]])
    y = pair.mean(1, keepdims=True)
    return Chapter(csr_matrix(x), size, pair, y, y, y, pair[::-1]).check()


def test_product_and_signs():
    a = affinity([0.01, 0.5, 0.75, 0.8], [0.9, 0.5, 0.25, 0.2])
    np.testing.assert_allclose(a, [1.0, 1.0, np.sqrt(0.75), 0.8])
    with pytest.raises(ValueError):
        affinity(-0.01, 0.5)
    d = Dictionary.build(["Lake ice lake.", "There is ice.", "More Lake.", "Snow fell."])
    v = np.tile([0.5, 0.4], (len(d.doc), 1))
    table = rival_table(d, v)
    for k in range(len(d.index)):
        p = d.doc[d.keys == k]
        assert np.all(table[k, p] == 0.5)
        np.testing.assert_allclose(table[k].sum(), 1.7)
    v[0, 1] = 1.0
    assert np.all(rival_table(d, v) <= 0.999)


def test_diminishing_returns():
    d = tiny()

    def f(s):
        return 1.0 - d.direct(sorted(s)).mean()

    allids = set(range(len(d.size)))
    for length in range(4):
        for sub in combinations(allids, length):
            s = set(sub)
            for i, j in combinations(allids - s, 2):
                first = f(s | {i}) - f(s)
                last = f(s | {j, i}) - f(s | {j})
                assert first >= last - 1e-14 and last >= -1e-14
    for repeat in (0.0, 0.35):
        coeff = d.effective([1, 3], repeat)
        np.testing.assert_allclose(d.direct([1, 3], repeat), np.exp(-coeff @ d.pair))


def test_exact_greedy():
    d = tiny()
    for method in METHODS:
        previous = set()
        caps = [7, 12, 19, 23, 35, 46]
        for cap, (ix, row) in zip(caps, d.path(method, caps), strict=True):
            assert ix == sorted(set(ix)) and d.size[ix].sum() <= cap
            assert row["gap"] < 1.0e-14
            if method != "restart":
                assert previous <= set(ix)
            previous = set(ix)
        assert len(previous) == 5
    for cap in range(4, 13):
        best = min(
            (i for i in range(len(d.size)) if d.size[i] <= cap),
            key=lambda i: (d.direct([i]).mean() - 1) / (d.size[i] + 4) ** 0.75,
        )
        assert best in next(d.path("portrait", [cap]))[0]


def test_volume_and_bad_archive():
    words = "The lake froze. Ice came. Her lamp fell. A lamp broke. The lake flooded. A boat sank."
    ed = Edition.parse(words, [(0, 5), (5, 11), (11, 17)])

    def model(d):
        return np.tile([0.45, 0.20], (len(d.doc), 1))

    array, meta, summary = compile_volume(ed, "demo", "41", model)
    assert meta[0]["chapters"] == 3 and len(summary) == 3 * len(METHODS)
    ranges = [(a, b) for a, b, yes in ed.ranges if yes]
    mask = positions(array, ed, ranges)
    assert mask.all()
    mask[0, -1, 0] = False
    with pytest.raises(ValueError):
        positions(np.packbits(mask, axis=2, bitorder="little"), ed, ranges)
