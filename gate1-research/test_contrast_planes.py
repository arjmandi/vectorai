import numpy as np
import pytest
from contrast_planes import compare, split


@pytest.mark.parametrize("n", (2, 4, 8))
def test_round_trip_and_margin(n):
    rng = np.random.default_rng(815 + n)
    bank = rng.normal(size=(n, 72))
    bits = set()
    for j, x in enumerate(bank):
        seq, index, rows = compare(bank, state=x)
        bits.add(tuple(seq))
        assert index == j
        other, candidate, axes = compare(bank, answers=seq)
        assert candidate == j and other == seq
        for (u, c, h), (v, d, g) in zip(rows, axes, strict=True):
            assert c == d and h == g and np.array_equal(u, v)
            assert abs(u @ x - c) >= h - 1.0e-10
        direction = rng.normal(size=x.shape)
        direction /= np.linalg.norm(direction)
        radius = 0.999 * min(a[2] for a in axes)
        assert compare(bank, state=x + radius * direction)[0] == seq
    assert len(bits) == n


def test_rejections():
    with pytest.raises(ValueError):
        split(np.ones((4, 2)))
    with pytest.raises(ValueError):
        compare(np.eye(4), answers=[1])
    with pytest.raises(ValueError):
        compare(np.eye(2), answers=[1], state=np.ones(2))
    with pytest.raises(ValueError):
        compare(np.eye(4), answers=[0, -1])
    with pytest.raises(ValueError):
        compare(np.eye(8), state=np.full(8, np.nan))
