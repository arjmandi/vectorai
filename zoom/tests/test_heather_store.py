from dataclasses import replace

import numpy as np
import pytest

from src.heather import Source
from src.heather_bank import bundle
from src.heather_store import (
    ABS,
    PROBS,
    REL,
    SHAPE,
    agreement,
    box,
    combine,
    decode,
    encode,
    measures,
    report,
    stream_sha,
    summary,
    unpack,
    winners,
)
from src.tulip import save


def piece(n, seq=0):
    a = np.random.default_rng(seq).exponential(size=(n, *SHAPE))
    a[..., list(PROBS)] /= a[..., list(PROBS)].sum(axis=0, keepdims=True)
    a[..., 4:7] = np.sort(a[..., 4:7], axis=-1)
    return a


def small():
    bank = {
        i: Source(np.arange(7 + i, dtype="i"), np.array([0, 1, -1, 1], "i"), 1, 2) for i in range(4)
    }
    q = [np.arange(i + 1, dtype="i") for i in range(5)]
    x = np.array([[0, 1], [2, 1], [1, 3], [2, 1]], "i")
    d = bundle(x, bank, q, np.array([3, 5], "i"))
    records = {}
    for i, j in np.ndindex(x.shape):
        t = piece(3, 10 + i * 2 + j)
        t[..., 1] = piece(3, int(x[i, j]))[..., 1]
        records[i, j] = encode(t)
    return d, records


def test_independent_repeatable_source_codes_and_reversible_storage(tmp_path):
    b, a = small()
    t = combine(b, a)
    assert t.verify(b) < 6e-4 and t.pairs() == 8
    for i, j in np.ndindex(b.ranks.shape):
        assert np.array_equal(t.item(i, j), decode(a[i, j]))
    f = tmp_path / "hello.npz"
    h = save(f, t.tables())
    r = unpack(f, b, h)
    assert stream_sha(r.tables().values()) == stream_sha(t.tables().values())
    with pytest.raises(ValueError):
        unpack(f, b, "wrong")
    with pytest.raises(ValueError):
        replace(t, ptr=t.ptr + 1).verify(b)
    with pytest.raises(ValueError):
        t.item(-1, 0)
    a[1, 1] = encode(piece(3, 77))
    with pytest.raises(ValueError):
        combine(b, a)
    a.pop((2, 0))
    with pytest.raises(ValueError):
        combine(b, a)


def test_positive_scaled_half_interval_and_stability():
    x = piece(1025, 128)
    x[..., 3] = np.geomspace(2.0**-50, 64, 1025)[:, None, None]
    z = encode(x)
    assert z.dtype == np.dtype("<f2")
    y = decode(z)
    assert np.all(abs(x - y) <= REL * x + ABS)
    v = agreement(x, z)
    assert v["underflow"] > 0 and v["mass"] < 6e-4 and v["largest"] > 0
    assert summary([v, v])["values"] == 2 * x.size
    assert summary([v, v])["mass"] == v["mass"]
    for bad in [np.inf, np.nan, 65.0, -1e-10]:
        u = x.copy()
        u[0, 0, 0, 3] = bad
        with pytest.raises(ValueError):
            encode(u)
    x[0, 0, 0, 0] += 0.01
    with pytest.raises(ValueError):
        encode(x)
    with pytest.raises(ValueError):
        decode(z.astype("f"))


def test_accounting_for_top_word_instead_of_only_norm():
    x = piece(3)
    x[..., 0] = np.array([0.41999, 0.42, 0.16001])[:, None, None]
    report = agreement(x, encode(x))
    assert report["top_actual"] == 1 and report["mass"] < 6e-4


def test_outward_proof_detects_near_ties_and_irregular_lengths():
    x = piece(3)
    x[..., 0] = np.array([0.41999, 0.42, 0.16001])[:, None, None]
    z = encode(x)
    lo, hi = box(z)
    assert (hi > lo).all()
    v = measures(x, z, 2)
    d, ok = winners(v)
    assert d[0] and not ok[0]
    a = piece(32, 321)
    one = measures(a, encode(a), 27193)
    r = report({(0, 0): one, (0, 1): v}, (1, 2))
    assert r["certain_raw"] == 1 and r["change_raw"] == 0 and len(r) == 16
    for i in range(1, 16):
        t = piece(100 + i, i)
        c = measures(t, encode(t), i + 7)
        u, s = winners(c)
        assert not (s & u).any()
