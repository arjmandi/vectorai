import numpy as np
import pytest

from src.guten_profiles import credit, profile
from src.guten_windows import solve


def test_independent_versus_class_marginals():
    a = profile([[0, 2], [1, 3]], widths=(1, 3))
    b = profile([[0, 3], [1, 2]], widths=(1, 3))
    assert credit(a, 1, 1) == 0 and credit(b, 1, 1) == 1
    for w in range(3, 8):
        t = np.arange(-10, 10)
        assert np.array_equal(credit(a, t, w), credit(b, t, w))


def test_identical_displays_after_rebuilding():
    s = [(a, b) for a in range(-12, 0) for b in range(2, 14)]
    p = profile(s, method="raw")
    r = profile(s)
    assert len(p.spans) == 144 and len(r.spans) == 12
    assert np.array_equal(r.amount, np.full(12, 12))
    for n in (260, 431, 1000):
        for offset in (0, 10, 220, n - 1):
            # Book edges can destroy individual pairs. The utility of legal displays survives.
            out = []
            for q in (p, r):
                z, m = q.emit([offset], [q.total], n)
                out.append(solve(z, np.rint(m).astype("i8"), n))
            assert np.array_equal(out[0].start, out[1].start)
            assert np.array_equal(out[0].gain, out[1].gain)


def test_weighted_cases():
    rng = np.random.default_rng(9071)
    for _ in range(200):
        n = int(rng.integers(1, 151))
        w = tuple(np.unique(rng.integers(1, 80, 5)))
        x = rng.integers(-51, 50, n)
        t = np.stack((x, x + rng.integers(1, 100, n)), 1)
        m = rng.integers(0, 100, n)
        m[0] += 1
        raw = profile(t, m, w, method="raw")
        rebuilt = profile(t, m, w)
        assert len(rebuilt.spans) <= len(raw.spans) and rebuilt.bound == 0
        count = int(rng.integers(1, 30))
        packed = profile(t, m, w, count, "compact")
        assert packed.bound <= 1 / count + 1e-14 and len(packed.spans) <= len(w) * count
        u = np.arange(-140, 80)
        for width in w:
            goal = credit(raw, u, width)
            assert np.array_equal(goal, credit(rebuilt, u, width))
            diff = np.max(abs(count * goal - credit(packed, u, width)))
            assert diff <= packed.bound * packed.total + 1e-8


def test_exactly_half_and_large_counts():
    for k in (1, 2, 3, 7):
        a = profile([[2, 4], [12, 15]], [10**15, 10**15], (5,), k, "compact")
        assert a.total == 2 * k * 10**15
        assert credit(a, 2, 5) == ((k + 1) // 2) * 2 * 10**15
    a = profile([[1, 200]], widths=(3,))
    assert len(a.spans) == 0 and a.total == 1 and credit(a, 1, 3) == 0


@pytest.mark.parametrize(
    "data,opts",
    [
        ([], {}),
        ([[-3, 2]], dict(k=0, method="compact")),
        ([[0, 0]], {}),
        ([[0, 1]], dict(widths=(1, 1))),
        ([[0, 1]], dict(counts=(0,))),
        ([[0, 1]], dict(counts=(-1,))),
        ([[1, 2]], dict(k=5)),
        ([[0, 2]], dict(counts=(1 << 60,), k=2, method="compact")),
    ],
)
def test_bad_entry(data, opts):
    with pytest.raises(ValueError):
        profile(data, **opts)
