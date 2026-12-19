import json

import numpy as np
import pytest

from src.clause_data import Book
from src.clean_serve import payload
from src.pack_permutation import arrange, consensus, difference


@pytest.mark.parametrize("seed", range(80))
def test_exact_returned(seed):
    g = np.random.default_rng(seed)
    n = g.integers(1, 10)
    d = g.integers(1, 11)
    ptr = np.r_[0, g.integers(1, 25, n).cumsum()]
    b = Book(
        "unit",
        tuple(map(str, range(d))),
        (),
        tuple(range(n)),
        ("dummy",) * n,
        tuple(map(str, range(ptr[-1]))),
        ptr,
    )
    shape = (ptr[-1], d)
    p = g.integers(0, 6, shape) / 5
    v = g.integers(1, 3, shape)
    z = g.integers(0, 4, shape) <= np.arange(3)[:, None, None]
    a = p, v, z
    q, w, y = [x.copy() for x in a]
    for i in range(seed % 20):
        r = (g.integers(ptr[-1]), g.integers(d))
        if i % 3 == 0:
            q[r] = 1 - q[r]
        elif i % 3 == 1:
            w[r] = 3 - w[r]
        else:
            y[:, r[0], r[1]] = g.integers(0, 4) <= np.arange(3)
    c = q, w, y
    tau = g.integers(6) / 5

    def views(x):
        return json.loads(payload(b, x[0], x[1], tau, x[2]))

    pairs = list(zip(views(a), views(c), strict=True))
    diff = difference(b, a, c, tau)
    assert diff["returned_pairs"] == sum(x != y for x, y in pairs)
    assert diff["documents"] == len({x[0] for x, y in pairs if x != y})
    assert diff["positive_pairs"] == sum(x[3] != y[3] for x, y in pairs)
    assert diff["card_changes"] == sum(
        t != u for x, y in pairs for t, u in zip(x[4], y[4], strict=True)
    )
    assert diff["visible_pairs"] == sum(x[4] != y[4] for x, y in pairs)
    assert diff == difference(b, c, a, tau)
    u, k = consensus(a, c)
    assert np.all(u >= np.minimum(p, q)) and np.all(u <= np.maximum(p, q))
    assert np.array_equal(k[p > q], v[p > q])
    assert np.array_equal(k[p < q], w[p < q])
    for before, after in zip((u, k), consensus(c, a), strict=True):
        assert np.array_equal(before, after)
    with pytest.raises(ValueError):
        difference(b, (p, v * 0, z), c, tau)
    with pytest.raises(ValueError):
        difference(b, a, c, -1.0)


@pytest.mark.parametrize("k", range(1, 18))
def test_partitions(k):
    rng = np.random.default_rng(k)
    groups = [[list(rng.permutation(k))] for _ in range(5)]
    assert arrange(groups, 5, k) is groups
    with pytest.raises(ValueError):
        arrange(groups, 4, k)
    groups[0][0].append(k - 1)
    with pytest.raises(ValueError):
        arrange(groups, 5, k)
