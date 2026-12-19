from itertools import product

import numpy as np
import pytest

from src.kapok import MODES, bitset, leaders, merge, unpack


@pytest.mark.parametrize("seed", range(3))
def test_spans(seed):
    rng = np.random.default_rng(seed)
    for n in range(13):
        scores = rng.integers(-2, 3, (n, len(MODES), 2)).astype("f2")
        length = rng.integers(0, 8, n)
        legal = rng.random((n, 2)) < 0.8
        head = np.concatenate(
            (scores.astype(float), scores.mean(axis=1, keepdims=True).astype(float)), axis=1
        )
        if seed == 0:
            scores.fill(0)
            head.fill(0)
        pairs = [
            (i, j)
            for i in range(n)
            for j in range(i + 1, n + 1)
            if legal[i, 0]
            and legal[j - 1, 1]
            and length[i]
            and length[j - 1]
            and length[i:j].sum() <= 30
        ]
        top = leaders(scores, length, legal)
        assert len(top) == min(len(pairs), 2)
        for k in range(len(MODES) + 1):
            order = sorted(pairs, key=lambda p: -(head[p[0], k, 0] + head[p[1] - 1, k, 1]))[:2]
            assert list(map(tuple, top[:, k])) == order


def test_bits():
    mat = np.array(list(product([0, 1], repeat=16)), dtype=bool)
    z = bitset(mat)
    assert len(set(z)) == len(mat) and z[-1] == 65535
    assert np.array_equal(unpack(z), mat)
    assert bitset(mat[:, :0]).sum() == 0


def test_merging():
    intervals = np.array([(0, 3), (1, 4), (1, 4), (0, 6)])
    a, b, c = ((1, 2),), ((1, 2), (2, 3)), ((3, 4),)
    asks = [(a, 0, 0, 0), (a, 0, 0, 1), (a, 3, 1, 1), (b, 1, 0, 3), (c, 6, 0, 1)]
    groups, vote, all_windows = merge(asks, intervals)
    assert groups == [a, b, c]
    assert all_windows.tolist() == [15, 15, 14]
    assert vote[0, 0, 0] == 3 and vote[0, 1, 3] == 2 and vote[1, 0, 1] == 8
    for extra in ((c, 1, 0, 0), (c, 6, 1, 1), (a, 0, 0, 1), (a, 1, 1, 1)):
        with pytest.raises(ValueError):
            merge([*asks, extra], intervals)
    assert merge([], intervals)[1].shape == (0, 2, 7)
