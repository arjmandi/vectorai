from itertools import product

import numpy as np
import pytest

from src.absence import Request
from src.plural import FIXED, LEVELS, POLICIES, menu, prepare, surface
from src.rates import direct
from src.rates_view import View, also


@pytest.mark.parametrize("size", (1, 2, 3, 4))
def test_menu(size):
    data = np.asarray(list(product((-1, 0, 1), repeat=2 * size)), "f").reshape(-1, 2)
    ptr = np.arange(0, len(data) + 1, size, dtype="i")
    left = np.tile(np.arange(size) * 2, len(ptr) - 1)
    view = View(data, ptr, left, left + 1)
    for i, j in zip(ptr[:-1], ptr[1:], strict=True):
        options, indices, values = menu(view.prices[i:j])
        assert len(set(options)) == len(options)
        assert np.all(np.diff(values) <= 0)
        weights = data[i:j].ravel()
        for k, price in enumerate(FIXED, 1):
            expected = direct(weights, price)[1] or options[0]
            assert options[indices[k]] == expected
        levels = set()
        for p in (4, 3, 2, 1, 0, -1, -2, -3):
            levels.add(direct(weights, p)[1] or options[0])
        assert levels == set(options)


@pytest.mark.parametrize("seed", range(16))
def test_fixed(seed):
    rng = np.random.default_rng(seed)
    n = 48
    widths = rng.integers(1, 63, n)
    ptr = np.r_[0, np.cumsum(widths)].astype("i")
    raw = rng.normal(0, 3, size=(ptr[-1], 2)).astype("f")
    left = np.hstack([np.arange(k) for k in widths]) * 2
    requests = [Request("A", "A " * int(k), "Who are these?") for k in widths]
    view = View(raw, ptr, left, left + 1)
    fee = 5.0
    q = prepare(requests, view, fee)
    assert (q.rows == np.flatnonzero(view.highest > fee)).all()
    for i, p in enumerate(LEVELS):
        out = q.render(q.fixed[:, i], n)
        expected = also(view.level(float(p)) if i else [()] * n, view.highest, fee, view.best)
        assert out == expected
    for name in POLICIES:
        f, mask = q.features(name)
        assert np.isfinite(f).all() and len(f) == int(mask.sum())
        assert np.array_equal(q.pick(np.where(mask, 0, -np.inf)), q.ptr[:-1])
    with pytest.raises(IndexError):
        q.render(q.ptr[1:], n)
    with pytest.raises(ValueError):
        q.pick(np.full(len(q.options), np.nan))
    with pytest.raises(TypeError):
        prepare([{}] * n, view, fee)


def test_same_numbers_distinct_text():
    a, b = "Mia not Joe", "Mia and Joe"
    spans = ((0, 3), (8, 11))
    features = [surface(Request("X", v, "Who?"), spans) for v in (a, b)]
    assert features[0] != features[1]
    with pytest.raises(ValueError):
        menu(np.array([[0, 1]]))
