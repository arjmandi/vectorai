import numpy as np
import pytest

from src.quince import NAMES, PREMIUMS, PROFILES, closing, independent, inventory, winners


def test_ties_and_reversals():
    n = 2
    p = np.zeros((n, 8))
    raw = np.zeros((n, 8, 7))
    raw[1, :, 2] = np.arange(8)
    order = np.array([np.arange(8)[::-1], np.arange(8)], "u1")
    value = closing(p, raw, np.ones_like(p))
    win = winners(order, value)
    independent(order, value, win)
    assert (win == order).all()
    raw[1, 6, 2] = 100
    new = winners(order, closing(p, raw, np.ones_like(p)))
    assert np.array_equal(win[..., :6], new[..., :6])
    assert (new[:, 1, -1] == 6).all()
    with pytest.raises(ValueError):
        independent(order, value, new)


def test_premiums_before_reading():
    rng = np.random.default_rng(4332)
    n = 4
    src = rng.uniform(size=(len(NAMES), n, 8))
    y = dict(prior=rng.normal(size=(n, 8)), head=rng.normal(size=(n, 8, 3)))
    d = inventory(y, src)
    assert len(d["order"]) == len(PROFILES) == 112
    for i, (name, u, v) in enumerate(PROFILES):
        p = src[NAMES.index(name)] * d["premium"][PREMIUMS.index((u, v))]
        assert np.array_equal(p.argmax(-1), d["order"][i, :, 0])
