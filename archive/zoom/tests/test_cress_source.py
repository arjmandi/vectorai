from collections import Counter

import numpy as np
import pytest

from src.cress_source import coverage, gram, reveal


def test_span_coverage_matches_independent_coordinate_sets():
    rng = np.random.default_rng(42)
    views = [(), ((2, 6),), ((0, 2), (4, 7), (33, 42)), ((3, 4), (43, 64)), ((10100000, 10100016),)]
    sets = [{j for a, b in v for j in range(a, b)} for v in views]
    forecasts = []
    for _ in range(10):
        a = rng.integers(0, 40, 120)
        b = a + rng.integers(1, 17, 120)
        s = np.column_stack([a, b])
        w = rng.integers(0, 20, len(a))
        forecasts.append((s, w))
    exact, mass, cos = coverage(views, forecasts)
    for i, shown in enumerate(sets):
        for j, (spans, w) in enumerate(forecasts):
            hist = Counter()
            v = np.zeros(6)
            for (a, b), c in zip(spans, w, strict=True):
                key = set(range(a, b))
                fraction = len(key & shown) / (b - a)
                v += c * np.array(
                    [
                        key <= shown,
                        a in shown,
                        (a + b - 1) // 2 in shown,
                        b - 1 in shown,
                        fraction,
                        fraction**2,
                    ]
                )
                if key <= shown:
                    hist[(a, b)] += c
            assert np.allclose(v / w.sum(), mass[i, j, :6])
            assert exact[i, j] == sum(hist.values())
            assert max(hist.values(), default=0) / w.sum() == pytest.approx(mass[i, j, -1])
    assert np.linalg.eigvalsh(cos).min() >= -1e-10
    assert np.all(cos[0] == 0)


def test_adjacent_views_are_canonical_and_blanks_have_zero_affinity():
    s = np.array([[0, 15], [0, 2], [9, 10]])
    a, b = reveal([(), ((0, 2), (5, 10))], s)
    assert a.tolist() == [[0, 0, 0], [7, 2, 1]]
    assert b[0][1].tolist() == [1, 1, 1]
    with pytest.raises(ValueError):
        reveal([((0, 3), (3, 4))], s)
    with pytest.raises(ValueError):
        reveal([((0, 5), (3, 8))], s)
    assert np.allclose(gram(np.array([[0.0, 0.0], [0.0, 4.0]])), np.diag([0, 1]))
