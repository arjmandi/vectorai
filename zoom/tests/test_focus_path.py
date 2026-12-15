from itertools import product

import numpy as np
import pytest

from src.focus_path import Focus, accounting, pack
from src.native import extension


def pairs(logits, cap, temp):
    n = len(logits)
    p = logits[:, 0, None] + logits[:, 1]
    d = np.arange(n)[None, :] - np.arange(n)[:, None]
    p = np.where((d >= 0) & (d < cap), p, -np.inf)
    p = np.exp((p - np.max(p)) / temp)
    return p / p.sum()


@pytest.mark.parametrize("seed", range(124))
def test_exact_path(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 9
    k = 1 + seed % 3
    x = rng.normal(size=(n, 3)) * rng.choice([0, 1, 1, 15, 1000])
    cap = 1 + seed % 6
    m = pairs(x, cap, 1.3)
    widths = [list(rng.integers(1, n + 2, 2)) + [n] for _ in range(k)]
    depth = rng.integers(1, 6, k).tolist()
    shoulders = rng.integers(0, 3, k).tolist()
    lower = rng.choice([0.0, 0.35, 0.8, 1.0], k).tolist()
    bonus = rng.choice([0.25, 0.7, 1.0])
    price = rng.choice([0.0, 0.03, 0.12, 0.19, 0.4])
    result = extension("focus_path").path(
        x, widths, depth, shoulders, bonus, price, lower, cap, 1.3
    )
    tables = []
    for layer, opts in enumerate(widths):
        v = {}
        h = shoulders[layer]
        for w in set(map(lambda a: min(a, n), opts)):
            for a in range(n - w + 1):
                b = a + w
                s = m[a:b, a:b].sum()
                if s + 1e-13 < lower[layer]:
                    continue
                inner = m[a + h : b - h, a + h : b - h].sum() if 2 * h < w else 0
                v[a, b] = (s, depth[layer] * (s + bonus * inner - price * w))
        tables.append(v)

    def feasible(t):
        return all(a <= c and b >= d for (a, b), (c, d) in zip(t, t[1:], strict=False))

    def score(t):
        return sum(u[j][1] for u, j in zip(tables, t, strict=True))

    best = max(score(t) for t in product(*tables) if feasible(t))
    got = [tuple(v.astype(int)) for v in result[:, :2]]
    assert feasible(got)
    np.testing.assert_allclose([result[0, 3], score(got)], [best, best], rtol=0.0, atol=2e-11)
    np.testing.assert_allclose(
        result[:, 2], [t[j][0] for t, j in zip(tables, got, strict=True)], atol=3e-13
    )


def example(rng, n):
    work, logits = [], []
    for _ in range(n):
        q = int(rng.integers(2, 26))
        m = int(rng.integers(1, 145))
        first = int(rng.integers(0, 40))
        z = rng.integers(110, 9800, m + q + 1, dtype="i")
        z[0], z[q - 1], z[-1] = 101, 102, 102
        work.append((z, (np.arange(len(z)) >= q).astype("i"), [(q, q + m, 3, first)]))
        logits.append(rng.normal(size=(m + first + 4, 3)))
    return work, logits


@pytest.mark.parametrize("seed", range(40))
def test_layout(seed):
    rng = np.random.default_rng(seed)
    work, logs = example(rng, 1 + seed % 11)
    method = ["peak", "center", "narrow", "joint"][seed % 4]
    f = (
        Focus((0,), ((25,),), False, method)
        if method == "narrow"
        else Focus((3, 7), ((50,), (22,)), bool((seed // 3) % 2), method)
    )
    layout = pack(work, logs, f)
    ids = layout.ids
    nodes = []
    source = []
    for t in range(12):
        before = ids.shape[1]
        if t in layout.cuts:
            index, ok = layout.cuts[t]
            ids = np.where(ok, np.take_along_axis(ids, index, 1), 0)
        source.append(before if f.bridge else ids.shape[1])
        nodes.append(ids.shape[1])
    np.testing.assert_array_equal(nodes, layout.shapes)
    np.testing.assert_array_equal(source, layout.transitions)
    for i, (_, a, b, k, start) in enumerate(layout.regions):
        row, _, [(u, v, j, s)] = work[i]
        n = start - s
        assert j == k and a == u and 0 <= n <= v - u - (b - a)
        np.testing.assert_array_equal(ids[i, : b + 1], np.r_[row[:a], row[a + n : b + n], 102])
        assert np.all(ids[i, b + 1 :] == 0)
    cost = accounting(layout)
    assert cost["raw"] == sum(len(v[0]) for v in work)
    assert cost["dots"] == len(work) * int(np.dot(nodes, source))
    assert cost["linear"] == 9 * cost["states"] + 3 * cost["qkv"]


def test_endpoint_counterexample():
    x = np.array([[22.0, -18.0], [0.0, 0.0], [-18.0, 22.0]])
    path = extension("focus_path").path(x, [[1]], [1], [0], 0.0, 0.0, [0.0], 3, 1.0)
    assert 0 < path[0, 2] < 1e-16
    with pytest.raises(ValueError):
        extension("focus_path").path(x, [[1]], [1], [0], 1.0, 0.0, [0.9], 3, 1.0)


@pytest.mark.parametrize(
    "op",
    [
        dict(at=(9, 5), widths=((45,), (20,))),
        dict(widths=((),)),
        dict(method="narrow"),
        dict(method="ignored"),
        dict(at=(2,), widths=((0,),)),
        dict(price=-1.0),
        dict(at=(45,), widths=((12,),)),
        dict(at=(5, 5), widths=((32,), (32,))),
    ],
)
def test_invalid(op):
    with pytest.raises(ValueError):
        Focus(**op)


def test_wrong_schedules():
    for logits, m in [
        (np.ones((4, 1)), [[2]]),
        (np.ones((3, 3)), [[1], [2]]),
        (np.ones((2, 2)), [[]]),
        (np.array([[np.inf, 2.0]]), [[1]]),
    ]:
        with pytest.raises(ValueError):
            extension("focus_path").path(
                logits, m, [1] * len(m), [0] * len(m), 1.0, 0.0, [0.0] * len(m), 30, 1.0
            )
