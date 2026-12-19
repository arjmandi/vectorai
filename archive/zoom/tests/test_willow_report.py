from collections import Counter

import numpy as np
import pytest

from experiments.willow_report import timing
from experiments.willow_test import NAMES, order
from src.willow import END, ledger


def test_permutations():
    a = order()
    check = np.arange(len(NAMES))
    assert a.shape == (60, 3, 12)
    assert np.array_equal(a, order())
    assert (np.sort(a, axis=2) == check).all()
    for block in np.split(a, 5):
        for rep in range(3):
            assert (np.sort(block[:, rep, :], axis=0) == check[:, None]).all()


def test_entries():
    a = order()[0]
    z = np.arange(12, dtype="u1")[:, None, None].repeat(4, 1).repeat(5, 2)
    oracle = np.zeros((4, 5), "u1")
    rows = {}
    for i, arr in enumerate(a):
        for s, j in enumerate(arr):
            rows["book", i, s] = dict(
                method=NAMES[j], differing=20 * int(bool(j)), seconds=j + [5, 1, 16][i]
            )
    med, mean = timing("book", a, rows, z, oracle)
    assert np.array_equal(med, np.arange(len(NAMES)) + 5)
    np.testing.assert_allclose(mean, np.arange(len(NAMES)) + 22 / 3)
    rows["book", 2, 3]["method"] = "unknown"
    with pytest.raises(ValueError):
        timing("book", a, rows, z, oracle)


@pytest.mark.parametrize("fixed,cap", [(a, b) for a in (0, 4, 5) for b in (True, False)])
def test_random_ledger(fixed, cap):
    rng = np.random.default_rng(42 + fixed + int(cap))
    depths = rng.integers(4, END + 2, (8, 32, 8), dtype="u1")
    tails = (
        np.full_like(depths, fixed * 48, dtype="u2")
        if fixed
        else rng.integers(0, 200, size=depths.shape, dtype="u2")
    )
    bill = ledger(depths, tails, cap, fixed)
    count = Counter()
    for n, w in zip(depths.ravel().tolist(), tails.ravel().tolist(), strict=True):
        count.update(head=192, bounds=2, norm=4 * int(cap))
        for _ in range(5, min(n, 11) + 1):
            count.update(head=48, bounds=2)
        if n > END:
            count.update(suffix=w, offsets=0 if fixed else 4)
    assert bill == dict(count, bytes=sum(count.values()))
