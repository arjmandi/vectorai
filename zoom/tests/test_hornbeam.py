from types import SimpleNamespace

import numpy as np
import pytest

from src.aspen import WIDTH, multiply
from src.hornbeam import DEPTHS, METHODS, Patch, conductors, cost, estimate, write_bill
from src.pine import Layout
from src.rowan import Input


def test_free_ends_and_harmonic_difference_equation():
    for kept in ([1, 6], [0, 2, 4, 5, 8], [4], [0, 8], list(range(9))):
        free, a, b, t = conductors(9, kept)
        active = np.asarray(kept)
        v = np.zeros(9)
        v[active] = active**2 + 1
        v[free] = (1 - t) * v[active[a]] + t * v[active[b]]
        z = np.pad(v, 1, mode="edge")
        np.testing.assert_allclose(np.diff(z, 2)[free], 0, atol=1e-14)
        np.testing.assert_allclose(v[: active[0] + 1], v[active[0]])
        np.testing.assert_allclose(v[active[-1] :], v[active[-1]])
        assert np.all(t[a == b] == 0)
        if len(kept) == 2:
            np.testing.assert_allclose(v[free], np.interp(free, active, v[active]))
    for k in ([], [-1], [3, 2], [4, 4], [9], [1.5]):
        with pytest.raises(ValueError):
            conductors(9, k)


def fixture(full=False):
    data = [np.arange(210, 220), np.arange(410, 415), np.arange(710, 716)]
    p = Input.make([([2054, 1001, 1029], q[:5] if i == 2 else q) for i, q in enumerate(data)])
    n = np.array(list(map(len, data)))
    start = np.r_[0, n.cumsum()[:-1]]
    tags = np.zeros((3, 10), dtype="i1")
    if full:
        tags[np.arange(10) < p.length[:, None]] = 2
    else:
        tags[0, [1, 5, 7]] = [2, 2, 1]
        tags[1, [1, 3]] = [2, 2]
        tags[2, 1] = 2
    return p, Layout.make(p, tags), start, n, np.concatenate(data)


@pytest.mark.parametrize("full", [False, True])
def test_one_exact_address_per_word_and_no_fallback_leak(full):
    p, path, starts, n, tokens = fixture(full)
    for t in DEPTHS:
        patch = Patch.make(p, path, starts, n, t).verify(p, path, tokens)
        assert patch.fallback.tolist() == [False, False, True]
        assert not patch.removed[-1].any()
        assert np.array_equal(
            p.ids[np.arange(len(n))[:, None], patch.originals()][patch.removed],
            tokens[patch.target[patch.removed]],
        )
        for i in range(len(n)):
            chosen = np.where(patch.word[i])[0]
            assert len(chosen) > 0 and np.all(patch.live[i, chosen])
            assert set(patch.a[i, patch.removed[i]]).issubset(chosen)
            assert set(patch.b[i, patch.removed[i]]).issubset(chosen)
            assert np.array_equal(patch.available[i, : p.begin[i]], np.ones(p.begin[i], bool))
        assert not (patch.removed.any() and full)
        for method in METHODS:
            z = cost(p, path, patch, t, method)
            assert (z["mac"] <= z["padded_mac"]).all()
            assert np.array_equal(z["fallback"] > 0, patch.fallback)
            assert (z["reference"] > 0).all() == (method == "fresh")
            if method in ("document", "masked"):
                assert not z["element"].any()
            if method == "masked":
                assert np.array_equal(z["mac"], z["baseline"] + z["fallback"])
        if full:
            assert np.array_equal(z["full"], z["baseline"])
    with pytest.raises(ValueError):
        Patch.make(p, path, starts, n - 2, 3)


def test_changes_only_at_document_positions_and_ties_left():
    p, path, start, n, _ = fixture()
    patch = Patch.make(p, path, start, n, 9)
    x = np.arange(patch.live.size).reshape(patch.live.shape).astype(float)
    x[~patch.word] = 1e10
    live = x[:, :, None]
    offline = np.zeros((*patch.a.shape, 1))
    first = x[0, patch.word[0]]
    assert len(first) == 2
    for name in ("document", "mean", "nearest", "half", "harmonic"):
        y = estimate(offline, live, patch, name)
        assert np.abs(y[patch.removed]).max() < 100
        assert np.isfinite(y).all()
        pair = patch.originals()[0] - p.begin[0]
        if name == "nearest":
            assert y[0, pair == 3].item() == first[0]
        elif name == "harmonic":
            assert y[0, pair == 3].item() == first.mean()
        elif name == "half":
            assert y[0, pair == 3].item() == 0.5 * first.mean()
        elif name == "mean":
            assert np.array_equal(np.unique(y[0]), [first.mean()])
        else:
            assert (y == 0).all()
    # Identity or constant translations of a signal are represented exactly.
    z = estimate(offline, np.full_like(live, 4), patch, "harmonic")
    np.testing.assert_allclose(z[patch.removed], 4)


def test_storage_and_computation_prices():
    real, padded = write_bill([2, 5], 3, 8)
    assert real == multiply(3 * (5 + 8), 3 * (25 + 64), 0)
    assert padded == 2 * multiply(24, 192, 0)
    assert WIDTH == 384
    with pytest.raises(ValueError):
        write_bill([2, 7], 3, 8)
    pack, path, start, n, _ = fixture()
    bad = SimpleNamespace(**{**vars(path), "first": np.zeros_like(path.first)})
    with pytest.raises(ValueError):
        Patch.make(pack, bad, start, n, 1)


def test_partial_pilot_bank_exact_addresses_and_repeats():
    from src.hornbeam_audit import collection
    from src.rowan_data import Stream

    _, _, _, n, tokens = fixture()
    x = Stream(tokens, np.r_[0, n.cumsum()], np.arange(2 * len(tokens)).reshape(-1, 2))
    r = np.array([2, 0, 2])
    s, k = collection(x, r, True)
    assert np.array_equal(k, [1, 0, 1]) and len(s.ids) == 16
    for i, j in zip(r, k, strict=True):
        assert np.array_equal(s.tokens(j), x.tokens(i))
        assert np.array_equal(s.slots[s.ptr[j] : s.ptr[j + 1]], x.slots[x.ptr[i] : x.ptr[i + 1]])
    assert collection(x, r, False)[0] is x
    with pytest.raises(ValueError):
        collection(x, [3], True)


def test_reference_does_not_consume_a_nan_under_mask():
    from src.hornbeam_audit import largest, reference

    p, path, start, n, _ = fixture()
    plan = Patch.make(p, path, start, n, 3)
    qkv = np.zeros((*plan.live.shape, 3 * WIDTH))
    kv = np.full((*plan.removed.shape, 2 * WIDTH), np.nan)
    qkv[:, :, 2 * WIDTH :] = 2
    qkv[~plan.live, WIDTH:] = np.nan
    assert np.allclose(reference(qkv, kv, plan, 12, True), 2)
    kv[plan.removed] = 0
    kv[plan.removed, WIDTH:] = 4
    want = 2 + 2 * plan.removed.sum(1) / plan.available.sum(1)
    out = reference(qkv, kv, plan, 12)
    assert largest(out, np.broadcast_to(want[:, None, None], out.shape)) < 1e-14
    with pytest.raises(ValueError):
        reference(qkv, kv, plan, 11)
