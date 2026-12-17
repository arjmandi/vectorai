from itertools import product

import numpy as np
import pytest

from src.fable_encoder import Call, channels, encode, joint_read, pack, pairs, runs


def identity(x, types):
    assert not np.any(types)
    return np.eye(128, dtype="f")[x]


def sum_right(x, types):
    return ((x - 1) * types).sum(1)


@pytest.mark.parametrize("size", [1, 2, 509, 510, 511, 1021, 2040])
def test_context_conservation(size):
    nums = list(range(size))
    parts = list(runs(nums, 510))
    assert sum(parts, []) == nums
    assert max(map(len, parts)) <= 510
    assert max(map(len, parts)) - min(map(len, parts)) <= 1


def test_prompt_only_conditions_computation():
    a = encode([[9, 10], [11] * 510], identity, [8, 7])
    assert np.array_equal(a.offsets, [0, 2, 512])
    assert len(a.ids) == 512 and 8 not in a.ids
    b = encode([[9, 10], [10, 11], [11, 12]], identity)
    scores = channels(a, b, block=3)
    assert len(scores) == 14
    assert np.array_equal(scores["late"], [[1, 0.5, 0], [0, 1, 1]])
    assert np.all(scores["minimum"] <= scores["late"])
    assert np.allclose(scores["soft"].sum(1), 1)
    assert np.allclose(scores["sharp"].sum(1), 1)
    for k, x in channels(a, b, block=512).items():
        assert np.allclose(x, scores[k])


def test_chunk_largest_and_padding():
    q = [[4], [9] * 12]
    d = [[2], [3] * 505, [6, 9, 10, 5], [2] * 1200]
    addr = list(product(range(2), range(4)))
    events = pairs(q, d, addr)
    expect = [
        max(sum(x - 1 for x in z.right) + 101 for z in events if z.index == j)
        for j in range(len(addr))
    ]
    actual, stats = joint_read(q, d, addr, sum_right)
    assert np.array_equal(actual, expect)
    assert stats["chunks"] > len(addr)
    assert stats["padded"] >= stats["pieces"]
    for k, (i, j) in enumerate(addr):
        left = [z.left for z in events if z.index == k]
        assert all(seq == q[i] for seq in left)
        assert sum((z.right for z in events if z.index == k), []) == d[j]


def test_empty_and_unsafe_input():
    for events in [[], [Call(0, [], [])], [Call(0, [0], [])], [Call(0, [1] * 511, [])]]:
        with pytest.raises(ValueError):
            list(pack(events))
    with pytest.raises(ValueError):
        list(pack([Call(0, [1] * 5, [])], max_tokens=4))
    with pytest.raises(ValueError):
        pairs([[1]], [[2]], [(0, -1)])
    with pytest.raises(ValueError):
        list(runs([], 256))
