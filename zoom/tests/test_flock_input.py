from types import SimpleNamespace

import numpy as np
import pytest

from src.data import key
from src.flock_input import Material, audit_requests, ranking
from src.reciprocal import Graph
from src.reciprocal_view import logistic


def example(seed):
    r = np.random.default_rng(seed)
    n, m = 3, 809
    ids = np.array([r.choice(m, 512, replace=False) for _ in range(n)])
    w = 10 + r.integers(30, 100, m)
    w[::5] = 15
    keep = np.flatnonzero(w >= 30)
    x = SimpleNamespace(
        qs=sorted(["one", "two", "three"], key=key),
        docs=["a " * a for a in w],
        ids=ids,
        cost=w[ids],
        scores=r.normal(size=ids.shape),
        original=r.normal(size=ids.shape),
        role=r.normal(size=(*ids.shape, 4)),
        book=3,
        summary=lambda: np.zeros((n, 7)),
    )
    paid = r.normal(size=ids.shape)
    y = dict(
        ids=np.array([r.permutation(keep) for i in range(n)]),
        marginal=r.normal(size=(n, len(keep))),
        count=(w[ids] >= 30).sum(1),
        linked=r.normal(size=(n, 8 * (2 * len(keep) - 9))),
    )
    return x, y, paid, keep


@pytest.mark.parametrize("seed", range(7))
def test_inputs(seed):
    x, y, paid, keep = example(seed)
    audit_requests(x.qs)
    f = Material.build(x, y, paid)
    d = f.design
    assert np.array_equal(f.ids, keep)
    for i, z in enumerate(d):
        v = x.ids[i]
        a = x.cost[i] >= 30
        b = np.searchsorted(keep, v[a])
        assert z[:, 2].sum() == len(b)
        for k, r in zip((3, 6, 9), (x.scores[i], paid[i], x.original[i]), strict=True):
            np.testing.assert_allclose(z[b, k], r[a])
            np.testing.assert_allclose(z[b, k + 2], ranking(r, v)[a])
        np.testing.assert_allclose(z[b, 12:16], x.role[i, a])
        p = logistic(y["marginal"][i])
        g = Graph(p, logistic(y["linked"][i]))
        logits = np.log(p + 16 * g.incoming())
        np.testing.assert_allclose(z[np.searchsorted(keep, y["ids"][i]), 22], logits)
        assert np.array_equal(f.score[i, np.searchsorted(keep, y["ids"][i])], logits)
        assert np.array_equal(keep[np.lexsort((keep, -f.score[i]))[:512]], f.address[i])
        assert np.array_equal(keep[np.argsort(z[:, 24])[:512]], f.address[i])


def test_duplicates():
    with pytest.raises(ValueError):
        audit_requests(["X", "X"])
    x, y, p, _ = example(11)
    x.qs = x.qs[::-1]
    with pytest.raises(ValueError):
        Material.build(x, y, p)
    with pytest.raises(ValueError):
        Material.build(x, y, p[:, 1:])
    x.cost[:] = 1
    with pytest.raises(ValueError):
        Material.build(x, y, p)
