import numpy as np
import pytest

from src.holly_path import Mini, example


def test_repeated_displays_and_one_candidate():
    z = Mini.make((3,), (1, 2, 3), [1])
    c, e, null, _, _ = z.know([np.diag([1, 0, 1])], 1, 2)
    a, paths, keys = z.measure(c, e, null, 1, True)
    assert a["initial"] and paths == [[0, 0, 0]] and keys == []
    m = Mini.make((3,), (2, 2, 2), [0, 1])
    c, e, null, _, _ = m.know([np.diag([1, 0, 1])], 1, 2)
    a, paths, keys = m.measure(c, e, null, 1, False)
    assert a["reused"] == 2 and len(keys) == 1 and paths[-1] == [1, 1, 1]
    m = Mini.make((2,), (0, 0, 1), [0])
    c, e, null, _, _ = m.know([np.diag([1, 2])], 1, 4)
    assert m.measure(c, e, null, 1, True)[1] == [[0, 0, 0]]


def test_sibling_branches_ties_and_mixed_sign_scoring():
    rng = np.random.default_rng(140)
    for n in range(1, 7):
        z = Mini.make((n,), (1, 3, n if n > 3 else 3))
        for _ in range(32):
            scores = rng.integers(-2, 3, size=(3, len(z.active)))
            assert z.brute(scores) == z.solver.best(scores.tolist())


def test_a_hidden_one_plus_shared_two_can_win_after_rounding():
    z = Mini.make((2, 1), (2, 2, 2), [2, 5])
    c, e, _, _, _ = z.know([np.diag([1, 0]), np.diag([2])], 1, 2)
    # First view has no mass, second view contains both nonzero atoms.
    assert z.measure(c, e, [(0, c[j]) for j, _, _ in z.runs], 3, True)[1][-1] == [1, 1, 1]
    z = Mini.make((2, 1), (2, 2, 2), [4, 5])
    c, e, _, _, _ = z.know([np.diag([1, 0]), np.diag([2])], 1, 2)
    assert z.measure(c, e, [(0, c[j]) for j, _, _ in z.runs], 3, True)[1][-1] == [1, 1, 1]


def test_two_passages_arbitrary_view_order_missing_answers():
    rng = np.random.default_rng(1898)
    for _ in range(100):
        v = rng.permutation(np.arange(1, 1 << 6))[:20].tolist() + [0]
        caps = tuple(sorted([int(rng.integers(1, 4)), int(rng.integers(2, 6)), 6]))
        z = Mini.make((4, 2), caps, v)
        w = int(rng.integers(1, 6))
        p = []
        for n in (4, 2):
            a, b = np.indices((n, n))
            p.append(rng.integers(0, 20, size=(n, n)) * ((a <= b) & (b - a < w)))
        c, e, null, base, ordered = z.know(p, w, int(rng.integers(1, 6)))
        for d in (1, 3, 13, 51):
            for bounds in (null, base, ordered):
                a, route, keys = z.measure(c, e, bounds, d, False)
                b, alt, reads = z.measure(c, e, bounds, d, True)
                assert a["rounds"] >= b["rounds"] and alt == route[: len(alt)]
                assert reads == keys[: len(reads)] and len(reads) == len(set(reads))


def test_invalid_read_and_zero_probabilities():
    z = Mini.make((4,), (1, 2, 4))
    c, e, null, _, _ = z.know([np.diag([0, 2, 1, 3])], 1, 3)
    with pytest.raises(ValueError):
        z.measure(c, [19] * len(e), null, 1, False)
    with pytest.raises(ValueError):
        z.measure(c, e, null, 0, True)
    with pytest.raises(ValueError):
        z.measure(c, e, [(0, 7)] * len(e), 1, True)
    t = example(3, 3, 2)
    assert len(t) == 13 and all(x["wrong"] == 0 for x in t)
    assert all(x["measurements"] == 0 for x in t if x["step"] == 1)
