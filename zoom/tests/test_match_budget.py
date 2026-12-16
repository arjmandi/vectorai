import itertools

import numpy as np
import pytest

from src.match_budget import allocation, audit, partition, quotas, schedule


def groupings(a):
    if not a:
        yield []
        return
    for p in groupings(a[1:]):
        yield [[a[0]], *p]
        for j, g in enumerate(p):
            yield p[:j] + [[a[0], *g]] + p[j + 1 :]


@pytest.mark.parametrize("heads", range(1, 8))
def test_all_groupings(heads):
    rng = np.random.default_rng(108 + heads)
    for r in range(4):
        sizes = rng.integers(10, 32, heads).tolist()
        if r == 0:
            sizes = [10] * heads
        candidates = list(groupings(list(range(heads))))
        for fee in (0, 0.5, 1, 7, 24, 80):
            groups = partition(sizes, fee)
            count = len(groups)
            charge = sum(g.slots + fee for g in groups)
            optimum = min(
                (sum(len(g) * max(sizes[i] for i in g) + fee for g in partition), len(partition))
                for partition in candidates
            )
            assert (charge, count) == optimum
            assert sorted(i for g in groups for i in g.heads) == list(range(heads))
            assert all(g.width == max(sizes[i] for i in g.heads) for g in groups)


@pytest.mark.parametrize("floor", [0, 1, 3, 4])
def test_all_allocations(floor):
    rng = np.random.default_rng(453 + floor)
    for _ in range(5):
        h = rng.integers(0, 10, (4, 4))
        h = -np.sort(-h, axis=1)

        def score(sizes, h=h):
            return sum(sum(row[:n]) for row, n in zip(h, sizes, strict=True))

        for total in range(floor * 4, 17):
            assigned = allocation(h, total, floor)
            assert sum(assigned) == total
            best = max(
                score(p) for p in itertools.product(range(floor, 5), repeat=4) if sum(p) == total
            )
            assert score(assigned) == best


def test_fill():
    assert quotas([1, 1, 1], 11) == [4, 4, 3]
    assert quotas([1, 2, 3, 4], 30) == [3, 6, 9, 12]
    assert quotas([0.0, 1.0, 1.0], 7) == [0, 4, 3]
    rec = audit(np.array([[44, 33, 68], [44, 56, 35]]), 0)
    assert rec[0]["calls"] == 3 and rec[0]["slots"] == rec[0]["useful"] == 44 + 33 + 68 + 72
    rec = audit(np.array([[44, 33, 68], [44, 56, 35]]), 1e5)
    assert rec[0]["calls"] == 1 and rec[0]["slots"] == 3 * (68 + 24)
    assert allocation(np.ones((4, 3)), 8, 1) == [3, 3, 1, 1]


def test_reject(tmp_path):
    p = tmp_path / "test.json"
    p.write_text("{}")
    with pytest.raises(ValueError):
        schedule(p)
    with pytest.raises(ValueError):
        allocation(np.array([[1, 2]]), 2, 1)
    with pytest.raises(ValueError):
        allocation(np.array([[2, 1]]), 3, 1)
    with pytest.raises(ValueError):
        partition([], 0)
