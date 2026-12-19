from types import SimpleNamespace

import numpy as np
import pytest

from src.laurel import FRACTIONS, LIMIT, MENU, PREFERENCE, TEMP, legal, optimum, schedule


def sample(seed):
    rng = np.random.default_rng(seed)
    lengths = np.array([1, 5, 7, 18, 38, 53])
    n = len(lengths)
    logits = rng.normal(size=(n, lengths[-1] + 1, 2))
    loc = np.zeros((n, 43), int)
    ok = np.zeros_like(loc, dtype=bool)
    ok[:, 0] = True
    for i, m in enumerate(lengths):
        v = np.sort(rng.choice(m, size=1 + m // 2, replace=False)) + 1
        slots = np.sort(rng.choice(42, len(v), replace=False)) + 1
        loc[i, slots] = v
        ok[i, slots] = True
    gold = np.array([[0, 0], [0, 2], [5, 7], [-1, -1], [12, 16], [42, 49]])
    neg = np.array([0, 1, 0, 0, 1, 0], bool)
    return logits, lengths, loc, ok, gold, neg


@pytest.mark.parametrize("seed", range(32))
def test_law(seed):
    args = sample(seed)
    last, valid, teacher, cost = legal(*args)
    logits, lengths, loc, ok, gold, neg = args
    for i, n in enumerate(lengths):
        pairs = [(0, 0)] + [
            (s, t) for s in range(1, n + 1) for t in range(s, min(s + LIMIT, n + 1))
        ]
        z = np.array([logits[i, s, 0] + logits[i, t, 1] for s, t in pairs]) / TEMP
        m = np.exp(z - z.max())
        law = dict(zip(pairs, m / m.sum(), strict=True))
        good = np.flatnonzero(ok[i])
        reference = {(s, t) for s in good for t in good if (loc[i, s], loc[i, t]) in law}
        out = {(s, last[i, s, j]): j for s, j in np.argwhere(valid[i])}
        assert set(out) == reference
        assert np.all(teacher[i][~valid[i]] == 0) and np.all(cost[i][~valid[i]] == 0)
        a, b = gold[i]
        for s, t in out:
            x, y = loc[i, s], loc[i, t]
            check = law[x, y]
            assert np.isclose(check, teacher[i, s, out[s, t]], rtol=1.0e-6, atol=1.0e-10)
            here = cost[i, s, out[s, t]]
            if neg[i]:
                assert here == float(x > 0)
            elif not 0 <= a <= b < n:
                assert here == 0
            else:
                q = set(range(a, b + 1))
                answer = set(range(x - 1, y)) if x else set()
                assert np.isclose(here, 1.0 - 2 * len(q & answer) / (len(q) + len(answer)))


@pytest.mark.parametrize("seed", range(128))
def test_optimal(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 9
    m = rng.random(n) * (rng.random(n) < 0.4)
    m /= max(1.0, m.sum())
    u = rng.random(n)
    beta = 0.0 if seed % 8 == 0 else rng.random() * 2.0
    p, s = optimum(m, u, beta)
    assert np.isclose(p.sum(), 1.0) and (p >= 0).all() and (p[m > 0] > 0).all()
    np.testing.assert_allclose(p * (s + beta * (u.max() - u)), m, atol=1.0e-12)
    other = rng.dirichlet(np.ones(n), size=200)

    def value(x):
        return np.log(x.clip(min=1.0e-300)) @ m + beta * (x @ u)

    assert value(p) + 1.0e-11 >= value(other).max()


def test_vanishing_prior():
    np.testing.assert_allclose(optimum([0.4, 0], [0, 1], 0.5)[0], [0.8, 0.2])
    np.testing.assert_allclose(optimum([0.4, 0], [0, 1], 0.2)[0], [1.0, 0])
    np.testing.assert_allclose(optimum([0, 0], [0, 1], 0.5)[0], [0.0, 1.0])
    np.testing.assert_allclose(optimum([0.1, 0.2], [0, 1], 0)[0], [1 / 3, 2 / 3])
    with pytest.raises(ValueError):
        optimum([0.1, -0.2], [0, 1], 0.1)


def test_batches():
    train = SimpleNamespace(book=SimpleNamespace(data=SimpleNamespace(lengths=np.arange(1021))))
    pool = {"a": train, "b": train}
    a = schedule(pool, False)
    b = schedule(pool, False)
    assert len(a) == 64 and len(MENU) == 8 and len(set(MENU)) == 8
    for (k, i, f), (h, j, g) in zip(a, b, strict=True):
        assert k == h and np.array_equal(i, j) and f == g
    for j in range(0, len(a), 8):
        assert sorted(f for _, _, f in a[j : j + 8]) == sorted(FRACTIONS)
    for k in pool:
        assert np.array_equal(
            np.sort(np.concatenate([ix for r, ix, _ in a if r == k])), np.arange(1021)
        )


def test_device_gradient():
    mx = pytest.importorskip("mlx.core")
    from src.laurel_device import joint

    args = sample(54)
    last, valid, t, c = legal(*args)
    y = np.random.default_rng(16).normal(size=(*args[2].shape, 2)).astype("f")
    vals = tuple(map(mx.array, (last, valid, t, c)))
    obj, grad = mx.value_and_grad(lambda x: joint(x, *vals))(mx.array(y))
    g = np.zeros_like(y)
    loss = 0.0
    for i in range(len(y)):
        u, v = np.nonzero(valid[i])
        w = last[i, u, v]
        z = (y[i, u, 0] + y[i, w, 1]).astype(float) / TEMP
        p = np.exp(z - z.max())
        p /= p.sum()
        m = t[i, u, v].astype(float)
        d = c[i, u, v].astype(float)
        loss += -np.log(p) @ m + PREFERENCE * p @ d
        dz = (p * m.sum() - m + PREFERENCE * p * (d - p @ d)) / (len(y) * TEMP)
        np.add.at(g[i, :, 0], u, dz)
        np.add.at(g[i, :, 1], w, dz)
    assert abs(float(obj.item()) - loss / len(y)) < 1.0e-5
    np.testing.assert_allclose(np.asarray(grad), g, atol=1.0e-6, rtol=1.0e-5)
