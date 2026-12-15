import numpy as np
import pytest

from src.acquire_plan import MODES, Offers, fees
from src.acquire_rank import EXPERTS, LEXICAL, background, combine, expensive, lexical
from src.native import extension


@pytest.mark.parametrize("seed", range(47))
def test_offers(seed):
    rng = np.random.default_rng(seed)
    n, m = rng.integers(1, 12), rng.integers(32, 109)
    x = rng.integers(-20, 10, (n, m))
    anchor = rng.integers(0, m, (n, 7))
    guide = Offers(x, anchor)
    width = rng.integers(1, m)
    cost = fees(rng.integers(2, 512, size=m), "both")
    for block in (1, 3, n):
        for method in MODES:
            mask = guide.execute(cost, method, width, block)
            assert np.take_along_axis(mask, anchor, axis=1).all()
            assert not (mask[:-1] & ~mask[1:]).any()
            owned = np.zeros(m, bool)
            for i in range(0, n, block):
                ix = slice(i, min(i + block, n))
                ref = guide.admit(ix, owned, cost, "uniform", width)
                assert (mask[ix] == mask[i]).all()
                assert int(mask[i] @ cost) <= int(ref @ cost)
                owned = mask[i]


@pytest.mark.parametrize("seed", range(36))
def test_hidden(seed):
    rng = np.random.default_rng(seed)
    n, m = 3, 93
    x = rng.integers(-20, 10, (n, m), dtype="i8")
    y = rng.integers(-20, 10, (n, m), dtype="i8")
    cost = rng.integers(0, 5, m, dtype="i8")
    mask = rng.random((n, m)) < rng.random()
    core = extension("acquire")
    out = core.order(x, y, cost, mask)
    np.testing.assert_array_equal(out, core.order(x, np.where(mask, y, 1 << 40), cost, mask))
    for j in range(4):
        for i in range(n):
            ids = np.arange(m) if j < 2 else np.flatnonzero(mask[i])
            score = np.where(mask[i], y[i], x[i]) - (j % 2) * cost
            expected = ids[np.argsort(-score[ids], kind="stable")[:32]]
            item = out[j, i]
            np.testing.assert_array_equal(item[item >= 0], expected)
            assert (item[len(expected) :] == -1).all()


@pytest.mark.parametrize("seed", range(12))
def test_local_features(seed):
    rng = np.random.default_rng(seed)
    n, m = 6, 82
    x = {k: rng.integers(0, 6, (n, m)).astype("f") for k in LEXICAL}
    q = ["Who built this?"] * n
    sizes = rng.integers(1, 1000, m)
    features, ids = lexical(x, sizes, q)
    assert features.shape == (n, m, 58)
    assert ids.shape == (n, 24)
    assert (ids[:, 8:] == ids[0, 8:]).all()
    mask = np.zeros((n, m), bool)
    np.put_along_axis(mask, ids, True, axis=1)
    mask[:, 0:34] = True
    out = []
    for name, d in (("dense", 2), ("late", 32)):
        v = rng.uniform(-1, 1, (n, m, d)).astype("f")
        z = expensive(v, background(v, ids), name)
        subset = np.where(mask[..., None], v, 0)
        h = expensive(subset, background(subset, ids), name)
        np.testing.assert_array_equal(h[mask], z[mask])
        out.append(h)
    for expert, width in zip(EXPERTS, [69, 100, 111], strict=True):
        assert combine(features, *out, expert).shape == (n, m, width)
