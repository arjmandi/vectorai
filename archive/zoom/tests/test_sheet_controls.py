from itertools import product

import numpy as np
import pytest

from src.claim_sheet import Topics
from src.obligation import transitions
from src.sheet_controls import answer_key, direct, pooled, price_views


@pytest.mark.parametrize("seed", range(140))
def test_reference_subset_transform(seed):
    rng = np.random.default_rng(seed + 1037)
    n = 2 + seed % 9
    d = int(rng.integers(1, 8))
    y = rng.random((n, d)) < rng.random() * 0.8
    c = rng.integers(1, 8, n)
    eligible = rng.random(d) < 0.8
    caps = np.arange(c.sum() + 1)
    sh, repeated, minimum = answer_key(y, c, eligible, caps)
    t = y[:, eligible & y.any(0)]
    k = t.shape[1]
    result = np.full(k + 1, 9999)
    again = np.full(k + 1, 9999)
    for bits in product([False, True], repeat=k):
        chosen = t[:, np.array(bits, bool)]
        result[sum(bits)] = min(result[sum(bits)], c @ chosen.any(1))
        again[sum(bits)] = min(again[sum(bits)], (c @ chosen).sum())
    np.testing.assert_array_equal(result, minimum)
    np.testing.assert_array_equal(sh, np.searchsorted(result, caps, side="right") - 1)
    np.testing.assert_array_equal(repeated, np.searchsorted(again, caps, side="right") - 1)


@pytest.mark.parametrize("seed", range(26))
def test_allocate_separately(seed):
    rng = np.random.default_rng(seed + 59)
    d, b = 3, 7
    gain = rng.random((d, b)).cumsum(1)
    actions, y = pooled(gain)
    brute = max(
        sum(gain[j, k] for j, k in enumerate(t)) for t in product(range(b), repeat=d) if sum(t) < b
    )
    assert actions.sum() <= b - 1
    assert y == pytest.approx(brute, abs=1.0e-12)
    assert y == pytest.approx(sum(gain[j, k] for j, k in enumerate(actions)), abs=1.0e-12)


@pytest.mark.parametrize("seed", range(22))
def test_controls_obey_actual_price_and_release(seed):
    rng = np.random.default_rng(seed + 137)
    n, d = 2 + seed, 5
    x = rng.random((n, d))
    w = rng.random(d)
    if seed % 9 == 0:
        w[:] = 0
    p, q = transitions(x, np.zeros_like(x), np.array([0, n]), "2.0")
    c = rng.integers(1, 10, n)
    board = Topics(p, q, c)
    caps = (5, 12, 23)
    seen = set()
    candidates = list(direct(board, p, q, x, w, caps=caps))
    _, price = price_views(p, q, c, w, caps=caps)
    for tag, a in candidates + list(price.items()):
        assert a.shape == (3, n)
        assert np.all(a @ c <= caps)
        if not tag.endswith("_single"):
            assert np.all(a[:-1] <= a[1:])
        assert tag not in seen
        seen.add(tag)
    assert len(seen) == 91
