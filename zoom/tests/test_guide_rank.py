from fractions import Fraction

import numpy as np
import pytest

from experiments.price_access import conditional, run_case
from src.guide_rank import (
    CHEAP,
    block,
    channel,
    collect,
    contrast,
    describe,
    guides,
)
from src.price_path import Inspector, ordered, quantize


@pytest.mark.parametrize("seed", range(47))
def test_no_hidden_scores(seed):
    r = np.random.default_rng(seed)
    n, m = 7, 65
    d = {k: r.normal(size=(n, m)).astype("f") for k in CHEAP}
    z = block(d)
    assert np.isfinite(z).all() and z.shape == (n, m, 44)
    size = r.integers(1, 21, m)
    ids = guides(z[..., -4], size)
    assert ids.shape == (n, 32)
    assert np.min(np.diff(np.sort(ids, axis=1), axis=1)) > 0
    v = r.uniform(0, 1, (n, m, 32)).astype("f2")
    chosen = collect(v, ids)
    local = channel(chosen[:, :12], chosen[:, 12:])
    trial = describe(z, contrast(v, local))
    poison = np.full_like(v, np.nan)
    key = r.integers(0, m, n)
    for i in range(n):
        poison[i, ids[i]] = v[i, ids[i]]
        poison[i, key[i]] = v[i, key[i]]
        given = poison[i : i + 1, ids[i]]
        known = channel(given[:, :12], given[:, 12:])
        only = poison[i : i + 1, key[i] : key[i] + 1]
        one = describe(z[i : i + 1, key[i] : key[i] + 1], contrast(only, known))
        assert np.isfinite(one).all()
        assert np.array_equal(one[0, 0], trial[i, key[i]])


@pytest.mark.parametrize("seed", range(40))
def test_guides_are_always_paid(seed):
    rng = np.random.default_rng(2027 + seed)
    n = 42
    h = rng.uniform(-7, 1, (1, n))
    idx = rng.choice(n, 16, replace=False)[None]
    d = dict(base=h, other=h + rng.normal(size=h.shape), anchors=idx)
    low, high, truth, seen = [v[0] for v in conditional(d, "other", 1.0)]
    assert seen.sum() == 16
    assert np.all(low[seen] == high[seen])
    c = quantize(np.log(rng.integers(1, 250, n)))
    k = rng.integers(1, 11)
    q = Inspector(low, high, c, k)
    path = q.finish(lambda indices: truth[indices])
    for p in (0, 1, Fraction(1, 3), Fraction(27, 100), Fraction(2, 7)):
        ids, raw = path.open(p)
        assert np.array_equal(ids, ordered(truth, c, k, p))
        assert np.array_equal(raw, truth[ids])
    results = list(run_case(low, high, truth, c, k, seen, np.ones(n, int), np.arange(1, n + 1)))
    assert results[0]["checks"] == 16 + sum(a[0] for a in q.trace)
    assert all(t["tokens"] == t["checks"] >= 16 for t in results)
    assert np.all(np.diff([t["checks"] for t in results[1:]]) >= 0)
    assert max(t["checks"] for t in results) == results[0]["checks"]


def test_equal_channels():
    v = np.ones((5, 36, 32))
    r = channel(v[:, :12], v[:, 12:])
    assert np.isfinite(contrast(v, r)).all()
    with pytest.raises(ValueError):
        channel(v[:, :0], v)
    with pytest.raises(ValueError):
        guides(v[:, :, 0], np.ones(27))
    with pytest.raises(ValueError):
        guides(v[:, :30, 0], np.ones(30))
