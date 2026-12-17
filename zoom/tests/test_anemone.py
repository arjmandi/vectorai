from random import Random

import pytest

from src.anemone import Class, PrefixMin, patterns, signed, sweep


def test_prefix_add_suffix_min():
    rng = Random(513)
    for n in range(1, 72):
        data = [0] * n
        t = PrefixMin(n)
        for k in (n, 0, *[rng.randrange(n + 1) for _ in range(100)]):
            w = rng.randint(-8, 8)
            data[:k] = [v + w for v in data[:k]]
            t.add(k, w)
            for i in {0, n - 1, rng.randrange(n)}:
                want = min(data[i:])
                assert t.least(i) == (want, data.index(want, i))
    with pytest.raises(ValueError):
        PrefixMin(0)


def test_alignment():
    x = Class.aligned((2, 6), (9, 14))
    for a in range(20):
        for b in range(20):
            assert x.applies((a, b)) == (2 <= a < 6 and 9 < b <= 14)
            assert Class.aligned((2, 6), (2, 6)).applies((a, b)) == (2 <= a < b <= 6)
    assert not x.applies(None)
    assert Class.known().applies(None)
    assert not Class.known().applies((2, 4))


@pytest.mark.parametrize(
    "bits,apertures",
    [
        ([1, 1], [(0, 2), (2, 4)]),
        ([1, 1, 0], [(0, 3), (2, 4), (1, 4)]),
        ([0, 1], [(0, 1)]),
        ([0], [(3, 1)]),
    ],
)
def test_inconsistent(bits, apertures):
    with pytest.raises(ValueError):
        Class.observe(apertures, bits)


def test_joint_and_identical():
    x = Class.observe([(0, 14), (0, 8), (10, 13), (3, 10)], [1, 0, 0, 0])
    frames = (((2, 9),), ((2, 9),), ((1, 12),), ((0, 8),))
    flags = patterns(x, frames)
    assert flags == {0, 4, 7}
    for fn in signed, sweep:
        assert fn(x, [(2, 9, 1), (2, 9, -1)])[0] == 0
        assert fn(x, [(1, 12, 1), (2, 9, -1)])[0] == 0
        assert fn(x, [(2, 9, 1), (1, 12, -1)])[0] == -1


def test_unbounded_class():
    x = Class.observe([(10, 13), (17, 19), (10, 11)], [0, 0, 0])
    assert x.applies(None)
    assert patterns(x, (((10, 13),), ((9, 13), (17, 26)), ((17, 19),))) == {0, 2}
    for fn in signed, sweep:
        assert fn(x, [(10, 13, -1), (17, 19, -1)]) == (0, None)
        assert fn(x, [(10, 13, -3), (17, 26, -2)])[0] == -2
        assert fn(x, [(14, 15, 2), (17, 26, 5)]) == (0, None)
        assert fn(Class.known(), [(14, 15, -5)]) == (0, None)
        assert fn(Class.observe([], []), []) == (0, None)
