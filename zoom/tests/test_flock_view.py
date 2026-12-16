from types import SimpleNamespace

import numpy as np
import pytest

from src.extent import BUDGET, allocate
from src.flock_view import (
    METHODS,
    MIX,
    PROTECT,
    candidates,
    chosen,
    display,
    extra,
    paid_part,
    preserve,
    protect,
    ranks,
)
from src.reciprocal_view import WIDTHS


@pytest.mark.parametrize("seed", range(7))
def test_protected(seed):
    r = np.random.default_rng(seed)
    n = 42
    p = SimpleNamespace(book=np.arange(n) // 38, ticket=r.permutation(n))
    width = allocate(p, r.random((n, 504)).cumsum(1) / 100)
    z = protect(width, p)
    assert np.min(np.diff(z.astype(int), axis=1)) >= 0
    assert np.array_equal(z.sum(0), n * BUDGET)
    np.testing.assert_array_equal(z[:, : PROTECT - 7], np.tile(BUDGET[: PROTECT - 7], (n, 1)))
    a = np.stack([r.choice(1300, 512, replace=False) for _ in range(n)])
    b = np.stack([r.choice(1300, 512, replace=False) for _ in range(n)])
    w = preserve(a, b)
    for i, v in enumerate(w):
        assert len(set(v)) == 512 and set(v[:PROTECT]) >= set(b[i, :64])
        assert np.array_equal(v[:32], a[i, :32])
    assert np.array_equal(preserve(a, a), a)
    with pytest.raises(ValueError):
        protect(width + 1, p)
    with pytest.raises(ValueError):
        protect(width, p, 512)


@pytest.mark.parametrize("seed", range(7))
def test_held(seed):
    r = np.random.default_rng(seed)
    words = r.integers(10, 290, size=716)
    ids = np.flatnonzero(words >= 30)
    n, m = 11, len(ids)
    t = dict(
        ids=ids,
        count=r.dirichlet(np.ones(4), size=n),
        paid=r.integers(-2, 3, (n, m)).astype(float),
        seen=r.random((n, m)) > 0.4,
        probability=0.001 + 0.2 * r.random((n, m)),
        score=r.normal(size=(n, m)),
    )
    scores = candidates(t)
    pars = {k: sorted(v)[seed % len(v)] for k, v in scores.items()}
    hybrid = extra(t, scores, pars)
    pars.update({k: sorted(v)[seed % len(v)] for k, v in hybrid.items()})
    fixed = chosen(t, pars)
    merged = {**scores, **hybrid}
    assert set(fixed) == set(METHODS)
    for k, v in fixed.items():
        assert np.array_equal(v, merged[k][pars[k]])
        order, z, ends = display(t, v, words, 0.75)
        assert np.array_equal(order, ids[np.argsort(-np.log(v), axis=1, kind="stable")[:, :512]])
        assert np.all(np.diff(ends, axis=1) >= 0)
        for row, steps in zip(z, ends, strict=True):
            for d, cap in zip(steps, WIDTHS, strict=True):
                assert min(row[:d]) >= 0 and words[row[:d]].sum() <= cap and len(set(row[:d])) == d
    with pytest.raises(ValueError):
        paid_part(dict(t, ids=t["ids"][::-1]))
    with pytest.raises(ValueError):
        display(t, v * 0.0, words, 0.75)
    for j in range(n):
        pos = np.lexsort((ids, -t["paid"][j]))
        keep = pos[t["seen"][j, pos]]
        np.testing.assert_allclose(paid_part(t)[j, keep], 1 / (33 + np.arange(len(keep))))
        assert np.all(paid_part(t)[j, ~t["seen"][j]] == 0.0)
        assert set(ranks(t["paid"])[j]) == set(range(1, m + 1))
    assert pars["single_mix"] in MIX
