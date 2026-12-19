"""Verify whole queues above the former witness word limit."""

import numpy as np
import pytest

from src.review_discount import spend


@pytest.mark.parametrize("n", (32, 33, 49, 50, 128))
@pytest.mark.parametrize("cap", (4, 6, 8, 12, 16, 24, 32))
def test_wide(n, cap):
    rng = np.random.default_rng(cap + n)
    d = rng.random(n)
    v = np.column_stack([np.zeros(n), d])
    w = spend(v, [4, 32], cap)
    take = int((cap * n - n * 4) // 28)
    assert (w == 32).sum() == take
    assert np.isclose(d[w == 32].sum(), np.sort(d)[::-1][:take].sum())
