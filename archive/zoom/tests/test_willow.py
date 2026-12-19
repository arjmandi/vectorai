import numpy as np
import pytest

from src.native import extension
from src.willow import (
    BINS,
    CELLS,
    COUNT,
    DIM,
    END,
    LIMIT,
    METHODS,
    START,
    VALUES,
    check_raw,
    histogram,
    ledger,
    request,
    train,
)
from src.willow_check import certificate, enclose


def data():
    rng = np.random.default_rng(87322)
    a = rng.standard_normal((13, CELLS, DIM))
    a /= np.linalg.norm(a, axis=2, keepdims=True)
    a[0] = 0
    a[0, 0, 1] = -0.0
    a[1] = a[1, 3]
    a[2, 1:] = a[2, 0]
    a[2, 7, 3] += 0.00003
    a[3, :4] = 0
    a[4:6] *= 1e-5
    q = rng.normal(size=(6, DIM))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[2] = 0
    q[3] = 0
    q[3, 3] = 1
    q[5] = a[1, 0]
    ix = np.repeat(np.arange(len(a))[None, :], len(q), axis=0)
    return a.astype("f2"), *request(q, ix, len(a))


@pytest.mark.parametrize("kind", METHODS)
def test_all_patterns(kind):
    # All non-NaN, finite half-precision numbers in [-1,1], including both zeros.
    bits = np.r_[np.arange(COUNT), 32768 + np.arange(COUNT)].astype("u2")
    ordered = bits.view("f2")
    blocks = []
    acc = 0.0
    block = []
    for z in ordered:
        if acc + float(z) ** 2 > 1.01 or len(block) == DIM:
            blocks.append(block)
            block = []
            acc = 0.0
        block.append(z)
        acc += float(z) ** 2
    blocks.append(block)
    x = np.zeros(((len(blocks) + 7) // 8, 8, DIM), "f2")
    rows = x.reshape(-1, DIM)
    for i, rec in enumerate(blocks):
        rows[i, : len(rec)] = rec
    code = train(np.ones(COUNT, "i8"), kind)
    p = code.encode(x)
    restored = p.recover()
    assert np.array_equal(restored, check_raw(x))
    assert np.array_equal(np.unique(restored), bits)
    assert p.size()["suffix"] == code.tail_bytes(x).sum()


@pytest.mark.parametrize("kind", METHODS)
def test_search(kind):
    x, q, ix = data()
    code = train(histogram(x), kind)
    assert code.size == BINS * 11
    p = code.encode(x)
    size = p.size()
    need = code.tail_bytes(x).reshape(-1, 8)
    assert size["suffix"] == need.sum()
    assert size["offsets"] == (0 if code.fixed else 4 * need.size)
    assert size["head"] == need.size * END * 48
    assert size["bounds"] == need.size * 2 * (END - START + 1)
    assert size["norm"] == need.size * 4
    np.testing.assert_array_equal(p.recover(), check_raw(x))
    v = extension("willow").Scan(check_raw(x))
    best, d, stats = certificate(code, x[ix], q)
    for fast in (True, False):
        assert np.array_equal(best, v.search(q, ix, fast))
    assert (best[:, :2] == 0).all() and (best[2] == 0).all()
    for cap, tag in ((False, "ball"), (True, "cap")):
        result, depth = p.search(q, ix, cap)
        assert np.array_equal(result, best)
        assert np.array_equal(d[tag], depth)
        assert (depth[:, :2] == END + 1).all() and (depth[2] == END + 1).all()
        price = ledger(depth, need[ix], cap, code.fixed)
        rows = [s for s in stats if s["bound"] == tag]
        assert sum(r["seen"] for r in rows) * 2 == price["bounds"]
        assert rows[-1]["remain"] == (depth == END + 1).sum()
        assert rows[-1]["settled"] == ((depth <= END).all(-1)).sum()
        assert price["bytes"] <= ix.size * 8 * (528 + 16 + 4 + 4 + 48 * 14)
    assert (d["cap"] <= d["ball"]).all()


def test_enclose():
    ranks = np.arange(0, 0x4401, dtype="u2").view("f2").astype("d")
    mid = (ranks[1:] + ranks[:-1]) * 0.5
    lo, hi = enclose(mid * mid)
    assert np.array_equal(hi, ranks[1:]) and np.array_equal(lo, ranks[:-1])
    a, b = enclose(ranks * ranks)
    assert np.array_equal(b, ranks) and np.array_equal(a[1:], ranks[:-1])


def test_small_and_sparse():
    assert VALUES[0] == 0 and VALUES[LIMIT] == 1 and np.all(np.diff(VALUES) > 0)
    x, q, ix = data()
    a = train(histogram(np.zeros_like(x)), "fitted")
    assert np.array_equal(a.encode(x).recover(), check_raw(x))
    p = a.encode(x)
    with pytest.raises(ValueError):
        p.search(q, ix + len(x), False)
    with pytest.raises(ValueError):
        p.search(q, np.full_like(ix, -1), True)
    with pytest.raises(ValueError):
        p.search(q * np.nan, ix, False)
    with pytest.raises(ValueError):
        a.encode(np.full_like(x, 1.1))
    with pytest.raises(ValueError):
        a.encode(np.full_like(x, np.inf))
    with pytest.raises(ValueError):
        a.encode(np.full_like(x, 0.2))
    with pytest.raises(ValueError):
        train(np.zeros(COUNT, "i8"), "fitted")
    with pytest.raises(ValueError):
        train(np.ones(COUNT, "i8"), "other")
