import numpy as np
import pytest

from src.aspen import (
    CONFIG,
    FULL,
    MENU,
    MODES,
    PRIMARY,
    SELECTION,
    Layouts,
    Plan,
    Route,
    background,
    bill,
    document_index,
)
from src.pine import visible
from src.rowan import Input


def group(seed):
    rng = np.random.default_rng(seed)
    q = [rng.integers(10, 1000, int(z)) for z in rng.integers(1, 48, 5)]
    pages = [rng.integers(110, 9000, int(z)) for z in rng.integers(1, 70, 5)]
    pages[-1] = rng.integers(113, 2000, 380)
    pack = Input.make(list(zip(q, pages, strict=True)))
    valid = visible(pack.length)
    v = rng.random((*valid.shape, 5)) * valid[:, :, None]
    return pack, pages, v / v.sum(1, keepdims=True)


@pytest.mark.parametrize("seed", range(16))
def test_fixed_background(seed):
    pack, pages, _ = group(seed)
    ids, ty, pos, ok = background(pages)
    index = document_index(pack, pages)
    i, j = np.nonzero(pack.doc)
    assert np.array_equal(ids[i, index[i, j]], pack.ids[i, j])
    assert np.all(ty[i, index[i, j]] == 1) and np.all(pos[i, index[i, j]] == j - pack.begin[i] + 16)
    assert np.all(pos[:, 0] == 0) and np.all(pos[:, 1] == 15)
    assert np.array_equal(ok, ids != 0)
    x, y, a, b = background(pages, pack.begin)
    for old, new in zip((ids, ty, ok), (x, y, b), strict=True):
        np.testing.assert_array_equal(old, new)
    np.testing.assert_array_equal(a[i, index[i, j]], j)
    with pytest.raises(ValueError):
        document_index(pack, list(reversed(pages)))
    with pytest.raises(ValueError):
        background(pages, np.full(len(pages), 511))


@pytest.mark.parametrize("seed", range(38))
def test_sources_and_bills(seed):
    pack, _, v = group(seed)
    selector, rate = SELECTION[seed % len(SELECTION)]
    path = Layouts.make(pack, v, selector, rate)
    p = path.layout
    assert np.all(p.keep == path.late.fresh & pack.doc)
    for section, idx, ok in ((path.early, p.early, p.first), (path.late, p.late, p.final)):
        inactive = pack.valid & ~section.fresh
        assert np.all(pack.doc[inactive])
        fresh = np.where(ok, idx, -1)
        full = np.broadcast_to(np.arange(pack.ids.shape[1]) + 1000, pack.ids.shape)
        fill = np.take_along_axis(np.column_stack((fresh, full)), section.index, axis=1)
        np.testing.assert_array_equal(fill, np.where(section.fresh, full - 1000, full))
        soft = section.mask(0.25)[:, 0, 0]
        np.testing.assert_allclose(
            np.exp(soft), np.where(section.fresh, 1, np.where(pack.valid, 0.25, 0)), atol=1e-7
        )
        assert np.array_equal(section.mask(1)[:, 0, 0], pack.valid)
    original = bill(pack, None, FULL)
    base = bill(pack, path, MODES["omit"])
    old = p.bill()
    for k, j in (
        ("layers", "token_layers"),
        ("padded_layers", "padded_layers"),
        ("pairs", "attention_pairs"),
        ("padded_pairs", "padded_pairs"),
    ):
        np.testing.assert_array_equal(old[j], base[k])
    for plan in CONFIG:
        b = bill(pack, path, plan)
        assert np.all(base["mac"] <= b["mac"]) and np.all(b["mac"] <= original["mac"])
        assert (b["padded_mac"] >= b["mac"]).all()
        if plan.stop - plan.start == 12:
            np.testing.assert_array_equal(b["pairs"], b["layers"] * pack.bill)
            np.testing.assert_array_equal(b["keys"] + b["layers"], original["layers"])


def test_all_routes():
    assert len(MENU) == len(set(MENU)) == 66 and PRIMARY in MENU
    assert len(MODES) == len(CONFIG) + 1
    pack, _, _ = group(5)
    with pytest.raises(ValueError):
        Route.make(pack, np.zeros((5, 10), "i"), np.ones((5, 10), bool))
    for mode in ("full", "masked", "omit", "other"):
        with pytest.raises(ValueError):
            Plan("bad", mode, 1, 6)
    with pytest.raises(ValueError):
        Plan("bad", "book", 2, 4, 0.0)


def test_device_heads():
    mx = pytest.importorskip("mlx.core")
    from types import SimpleNamespace

    from src.aspen_device import respond

    rng = np.random.default_rng(551)
    pack, _, p = group(3)
    path = Layouts.make(pack, p, "heat", 0.25)
    net = SimpleNamespace(h=12, d=32)
    for route, index0 in ((path.early, path.layout.early), (path.late, path.layout.late)):
        n, m = index0.shape
        y = rng.normal(size=(n, m, 1152)).astype("f")
        table = rng.normal(size=(*pack.ids.shape, 768)).astype("f")
        full = np.take_along_axis(
            np.concatenate((y[:, :, 384:], table), axis=1), route.index[:, :, None], axis=1
        )
        for w in (1.0, 0.25):
            z = np.asarray(
                respond(
                    net,
                    mx.array(y),
                    mx.array(table),
                    mx.array(route.index),
                    mx.array(route.mask(w)),
                )
            )
            for i in range(n):
                for h in (0, 7, 11):
                    key = slice(h * 32, h * 32 + 32)
                    logits = y[i, :5, key] @ full[i, :, key].T / np.sqrt(32)
                    logits += np.where(route.fresh[i], 0.0, np.log(w))
                    logits[:, ~pack.valid[i]] = -np.inf
                    p = np.exp(logits - logits.max(1, keepdims=True))
                    expected = (p / p.sum(1, keepdims=True)) @ full[
                        i, :, 384 + h * 32 : 384 + (h + 1) * 32
                    ]
                    np.testing.assert_allclose(z[i, :5, key], expected, atol=3e-5, rtol=1e-4)
