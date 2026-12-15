from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from src.hinge import crossing
from src.hinge_plan import GRID, LIMITS, Plan, decide, pair_value, prices, render
from src.marker_channel import channel
from src.marker_plan import panels
from src.show_evidence import add_best


@pytest.mark.parametrize("seed", range(124))
def test_pair(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(2, 8))
    k = int(g.integers(1, 5))
    p = g.uniform(size=n)
    c = g.integers(1, 8, n)
    i, j = g.choice(n, 2, replace=False)
    m = channel(p, g.dirichlet(np.ones(k), n), g.dirichlet(np.ones(k), n))
    caps = [0, 5, 10, 14, 24]
    choices = np.array(list(product([0, 1], repeat=n)))
    answer = pair_value(m, c, caps, i, j)
    for t, b in enumerate(caps):
        allowed = choices[choices @ c <= b]

        def optimum(prob, a=allowed):
            return np.prod(np.where(a, 1, 1 - prob), axis=1).max()

        base = optimum(p)
        acc = 0.0
        for u, v in product(range(k), repeat=2):
            q = p.copy()
            q[i] = m.true[i, u] / m.mass[i, u]
            q[j] = m.true[j, v] / m.mass[j, v]
            acc += optimum(q) * m.mass[i, u] * m.mass[j, v]
        assert abs(answer[t] - (acc - base)) < 1e-12
    single = crossing(p, c, caps).value(m)[0]
    assert np.all(answer + 1e-12 >= np.maximum(single[i], single[j]))


class Book(SimpleNamespace):
    def __len__(self):
        return len(self.rows)


def data(seed):
    g = np.random.default_rng(seed)
    n = 42
    k = 3
    b = Book(
        ptr=np.arange(0, n + 1, 14),
        keys=tuple(range(k)),
        words=g.integers(1, 250, n),
        rows=[slice(i, i + 14) for i in range(0, n, 14)],
    )
    text = np.repeat(np.arange(len(b)), k * 3)
    raw = g.uniform(size=(n, k))
    label = np.tile(np.repeat(np.arange(k), 3), len(b))
    dt = np.repeat(np.arange(len(b)), 14)
    base = dt[:, None] * k * 3 + np.arange(k)[None, :] * 3
    start = g.integers(0, 3, size=raw.shape)
    end = np.minimum(3, start + g.integers(1, 3, size=raw.shape))
    x = dict(
        text=text, topic=label, lower=base + start, upper=base + end, shared=raw, lexical=raw[::-1]
    )
    f = dict(
        plain=raw.ravel(), yes=g.dirichlet(np.ones(6), n * k), no=g.dirichlet(np.ones(6), n * k)
    )
    groups = panels(b, x, [np.array([2, 0]), np.array([1])])
    return b, x, f, groups


@pytest.mark.parametrize("seed", range(48))
def test_whole(seed):
    b, x, f, g = data(seed)
    z = prices(b, f, GRID)
    assert np.allclose(z["complete"], np.mean([z["cap" + str(h)] for h in LIMITS], axis=0))
    assert np.all(z["complete"] <= z["ideal"] + 1e-11)
    assert np.all(z["count"] <= z["idealcount"] + 1e-11)
    d = decide(g, x, f, 3, GRID, z)
    for k, v in d.items():
        v.verify(g, 3, k == "single")
        assert v.paid.sum() <= len(x["text"]) // 3
    assert np.array_equal(d["single"].paid, d["release"].paid)
    assert np.all(~d["single"].shown | d["release"].shown)
    for k in (
        "complete",
        "ideal",
        "mixed01",
        "primary",
        "constant",
        "cap48",
        "single",
        "count",
        "release",
    ):
        u = decide(g, x, f, 3, [k], prices(b, f, [k]))[k]
        assert np.array_equal(u.paid, d[k].paid)
        assert np.array_equal(u.shown, d[k].shown)
    for method in ("log", "prob"):
        nested = render(b, x["shared"], method)
        free = render(b, x["shared"], method, False)
        assert (nested[:-1] <= nested[1:]).all()
        assert np.array_equal(nested[-1], free[-1])
        for r in b.rows:
            for j in range(len(b.keys)):
                u = x["shared"][r, j]
                w = u if method == "prob" else -np.log1p(-u)
                val = add_best(w, b.words[r], LIMITS)[0]
                np.testing.assert_allclose(free[:, r, j] @ w, val)
                assert np.all(nested[:, r, j] @ w <= val + 1e-10)
                assert np.all(nested[:, r, j] @ b.words[r] <= LIMITS)


def test_wrong_markers():
    b, x, f, g = data(334)
    u = Plan.empty(x, True)
    with pytest.raises(ValueError):
        u.verify(g, 2, False)
    with pytest.raises(ValueError):
        decide(g, x, f, 2, ["foo"], {})
    with pytest.raises(ValueError):
        render(b, f["plain"], "log")
    with pytest.raises(ValueError):
        render(b, x["shared"], "missing")
    with pytest.raises(ValueError):
        prices(b, {**f, "plain": f["plain"][:-1]}, ["complete"])
    with pytest.raises(ValueError):
        u.verify(g, 1, True)
