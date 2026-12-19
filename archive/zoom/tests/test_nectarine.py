from collections import Counter
from itertools import product

import numpy as np
import pytest

from src.lychee import opportunity
from src.nectarine import (
    CAT,
    CHANGES,
    MODES,
    PREM,
    PRIMARY,
    RISKS,
    SIGNALS,
    distances,
    maximum,
    old,
    packages,
    raw_risks,
    route,
    routes,
    sharp,
)


def test_tight_supremum():
    # Coordinates count repeated occurrences. Include empty bags and novel words.
    a = np.asarray(list(product(range(4), repeat=3)))
    length = a.sum(1)
    c = np.minimum(a[:, None, :], a[None, :, :]).sum(2)
    f = 2 * c / np.maximum(1, length[:, None] + length[None])
    gap = np.max(np.abs(f[None, :, :] - f[:, None, :]), axis=-1)
    for i, j in product(range(len(a)), repeat=2):
        r = sharp(int(length[i]), int(length[j]), int(c[i, j]))
        assert gap[i, j] <= r + 1e-14
        assert (
            abs(
                gap[i, j]
                - maximum(
                    Counter(dict(enumerate(map(int, a[i])))),
                    Counter(dict(enumerate(map(int, a[j])))),
                )
            )
            < 1e-14
        )
        assert r + 1e-14 >= abs(f[i].max() - f[j].max())
    with pytest.raises(ValueError):
        sharp(2, 1, 2)


def test_disagreement():
    assert distances(("a", "b"), ("b", "a"), (0, 2), (4, 6)) == (1, 0, 1, 0)
    assert distances((), (), (0, 1), (0, 1)) == (0, 1, 0, 0)
    assert distances(("x", "x"), ("x",), (1, 3), (1, 2))[-1] == pytest.approx(1 / 3)


def test_extra_words():
    rng = np.random.default_rng(42)
    for _ in range(50):
        u, v = rng.integers(6, size=(2, 3))
        refs = np.array(list(product(*(range(int(k) + 1) for k in np.maximum(u, v)))))
        sizes = refs.sum(1)[:, None] + np.arange(50)

        def values(z, refs=refs, sizes=sizes):
            return 2 * np.minimum(refs, z).sum(1)[:, None] / np.maximum(1, z.sum() + sizes)

        best = np.max(np.abs(values(u) - values(v)))
        assert best == pytest.approx(
            maximum(Counter(dict(enumerate(map(int, u)))), Counter(dict(enumerate(map(int, v)))))
        )


def test_prices():
    rng = np.random.default_rng(42)
    n = 21
    data = dict(
        risks=rng.random((len(MODES), len(RISKS), n)),
        disagree=rng.random((len(MODES), len(SIGNALS), n)),
        empty_risk=rng.random((len(MODES), n)),
        order=np.argsort(rng.random((n, 8)), axis=1),
        forecast=rng.dirichlet(np.ones(9), size=(2, n))[:, :, :8],
        chosen=rng.integers(8, size=n),
    )
    for mode, (u, v) in enumerate(PREM):
        result = packages(data, mode, (u, v))
        w = 1 + u * (np.arange(8) >= 3) + v * (np.argsort(data["order"], axis=1) >= 3)
        risk = raw_risks(data, mode)
        assert np.array_equal(data["empty_risk"][mode], risk[0, 0])
        for h, k in product(range(len(RISKS)), range(len(CHANGES))):
            rival = [opportunity(p, data["chosen"], 1 - risk[h, k], w)[1] for p in data["forecast"]]
            assert np.allclose(
                result[h, k], np.maximum(1e-12, np.max(rival, axis=0)), rtol=0, atol=1e-14
            )


def test_no_local_intervention():
    assert route(PRIMARY) == (3, 0)
    assert routes()[3][0] == routes()[0][0]
    assert len({old(i) for i in range(len(CAT))}) == 8
    for i in range(0, len(CAT), 53):
        assert route(old(i)) == route(i)
