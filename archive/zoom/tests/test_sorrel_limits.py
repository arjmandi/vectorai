from types import SimpleNamespace

import numpy as np

from src.caraway_scope import END, WIDE, Scope
from src.sorrel_limits import INF, fit, minimum, signals


def example():
    bits = np.zeros(25, "i")
    bits[[3, 10, 15, 20, 24]] = END
    bits[7] |= WIDE
    return Scope.make(bits)


def test_cheapest_bridges_after_closure():
    s = example()
    t = [(1, 2), (7, 8), (9, 10), (12, 13), (22, 24)]
    assert fit(t, s) == 1 + 7 + 1 + 2 + 1
    assert fit(t, s, slots=1) == 23
    assert fit(t, s, whole=True) == 20
    assert fit([], s) == INF


def test_symmetric_and_clipped_cover():
    s = example()
    x = np.array([[0, 1], [9, 11], [18, 21]])
    assert minimum(s, x, [((3, 4),)], [0]).tolist() == [INF, 4, 4, 4, 4, 4]
    # The answer at word 4 is inside the wide guard even without expanding.
    assert (minimum(s, x, [((4, 5),)], [1]) == 7).all()
    assert (minimum(s, x, (), [0]) == INF).all()


def test_measure_probabilities_before_projection():
    e = SimpleNamespace(
        src=np.array([[0, 0, 9, 0, 5], [1, 1, 7, 3, 7], [2, 9, 12, 9, 10]]),
        pc=np.array([[[0, 0.2]], [[0, 0.1]], [[0, 0.9]]]),
        ps=np.array([[[0.2, 0.1]], [[0.3, 0.4]]]),
        father=np.array([0, 1]),
    )
    a = signals(e)
    assert a["involved"] == 2 and a["top_touch"] == 0 and a["touch"] == 1
    assert a["exact_bad"] == a["parent_bad"] == 1
    assert np.isclose(a["on_overlap"], 0.3)


def test_guarded_radius_matches_explicit_expansion():
    from src.sorrel_limits import MARGINS

    s = example()
    rng = np.random.default_rng(42)
    for _ in range(500):
        p, q = sorted(rng.choice(26, 2, replace=False))
        a, b = sorted(rng.choice(26, 2, replace=False))
        answer = []
        for r in range(26):
            x, y = s.close(max(0, p - r), min(25, q + r))
            if x <= a and b <= y:
                answer.append((r, y - x))
        expected = [min((v for r, v in answer if r <= limit), default=INF) for limit in MARGINS]
        assert minimum(s, np.array([[p, q]]), [((a, b),)], [0]).tolist() == expected
