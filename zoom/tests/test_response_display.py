import numpy as np
import pytest

from experiments.response_read import heads, legacy
from src.bearings import cosine
from src.novel_control_place import unpack
from src.response_audit import SOURCES, WRITE
from src.response_display import arrange, bundle, displays, methods, mode_layout


def test_private_coefficients_only():
    data = dict(
        k=np.ones((12, 256, 32), "e"), v=np.ones((12, 256, 32), "e"), b=np.zeros((12, 256), "e")
    )
    assert len(heads(data)) == 12
    with pytest.raises(ValueError):
        heads(data | dict(original_query=np.ones((2000, 384), "f")))
    with pytest.raises(ValueError):
        heads(data | {"k": data["k"].astype("f")})


def test_address_panel_is_complete():
    menu = methods()
    assert len(menu) == len(set(menu)) == 226
    for name in SOURCES:
        for record in WRITE:
            group = [
                s for s in menu if s.writer == name and s.address == record and s.format == "packed"
            ]
            assert len(group) == 23 and any(s.reader == "draw65537" for s in group)
            assert all(s.name().split("__")[2] == s.reader for s in group)


def test_native_ranking_and_word_contract():
    pytest.importorskip("pybind11")
    menu = methods()[:2]
    n, m = 3, 47
    rng = np.random.default_rng(9074)
    words = rng.integers(10, 48, size=m, dtype="i")
    ids = np.tile(np.arange(m, dtype="i"), (n, 1))
    caps = mode_layout(n)
    orders = []
    layouts = {k: [] for k in caps}
    for _ in menu:
        x = rng.integers(-2, 4, (n, m)).astype("d")
        order, book = arrange(x, ids, words, caps)
        np.testing.assert_array_equal(order, np.argsort(-x, axis=1, kind="stable")[:, :32])
        orders.append(order)
        for k, r in book.items():
            layouts[k].append(r)
    data = bundle(menu, orders, layouts)
    for k in caps:
        placed = displays(data, menu, k)
        for i, u in enumerate(placed.choices):
            start = unpack(u, n, m, len(caps[k][0]))
            active = (start[:, None, :] > 0) & (
                start[:, None, :] <= np.arange(1, 1 + caps[k].shape[1])[None, :, None]
            )
            counted = (active * words).sum(-1)
            assert (counted <= caps[k]).all()
            assert np.all(np.diff(active.astype(int), axis=1) >= 0)
            np.testing.assert_array_equal(counted, placed.costs[i])
    with pytest.raises(ValueError):
        displays(data, list(reversed(menu)), "short")


def test_reproduces_earlier_control():
    rng = np.random.default_rng(781)
    x = rng.uniform(size=(3, 384))
    y = rng.normal(size=(31, 384))
    np.testing.assert_array_equal(legacy(x, y.astype("f")), cosine(x) @ cosine(y).T)
