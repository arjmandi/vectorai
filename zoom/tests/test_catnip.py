from itertools import combinations, product

import numpy as np

from src.catnip import KINDS, TARGETS, Flow, catalog, incidence, loss, masks, zeta


def test_nested_envelope():
    for n in range(1, 6):
        for lengths in product((1, 2, 4), repeat=n):
            cat, raw = catalog(lengths, (2, 4))
            feasible = []
            for x in range(1 << n):
                for y in range(1 << n):
                    if x & y == x:
                        cost = incidence(np.array([x, y]), n) @ lengths
                        if cost[0] <= 2 and cost[1] <= 4:
                            feasible.append((x, y))
            exact = [
                (x, y)
                for x, y in feasible
                if not any((x, y) != (s, t) and x & s == x and y & t == y for s, t in feasible)
            ]
            assert set(map(tuple, cat)) == set(exact)
            for i, cap in enumerate((2, 4)):
                want = [x for x in range(1 << n) if (incidence(x, n) @ lengths) <= cap]
                assert sorted(raw[i]) == [
                    x for x in want if not any(x != z and x & z == x for z in want)
                ]


def test_adjoint():
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, 7, 64))
    s = zeta(a)
    for i in range(64):
        v = a[:, [j for j in range(64) if j & i == j]]
        np.testing.assert_allclose(s[:, i], v.sum(1), atol=1e-14)
    np.testing.assert_allclose(np.sum(b * s), np.sum(a * zeta(b, True)), atol=1e-12)


def direct(x, f, kind, goal):
    total = 0.0
    for j, row in enumerate(f.members):
        edges = [e for e in range(f.bits) if goal == "all" or f.target[j] >> e & 1]
        space = [range(f.ptr[i], f.ptr[i + 1]) for i in row]
        for places in product(*space):
            p = np.prod(
                [
                    np.exp(x[q]) / np.exp(x[list(r)]).sum()
                    for q, r in zip(places, space, strict=True)
                ]
            )
            for w in (0, 1):
                group = [sum(int(f.seen[q, w] >> e & 1) for q in places) for e in edges]
                if not group or kind == "joint":
                    a = float(all(group))
                elif kind == "pair":
                    a = np.mean([v > 0 for v in group])
                else:
                    a = np.mean(group) / 2
                total += a * p
    return total / (2 * len(f.members))


def test_independent_derivative():
    rng = np.random.default_rng(37)
    members = np.array([[5, 2, 0, 1], [7, 4, 3, 6]])
    ptr = np.arange(0, 17, 2)
    seen = np.zeros((16, 2), dtype="i")
    for row in members:
        for i, k in enumerate(row):
            a = [1 << j for j, p in enumerate(combinations(range(4), 2)) if i in p]
            m = np.array([[0, 1], [2, 7]])
            seen[2 * k : 2 * k + 2] = masks(m, a, 3)
    path = rng.normal(size=(16, 5))
    beta = rng.normal(size=5)
    for required in [[0, 0], [6, 33], [62, 21], [9, 63]]:
        f = Flow(ptr, seen, members, np.array(required)).prepare()
        for kind, goal in product(KINDS, TARGETS):
            v, d = f.reward(path @ beta, kind, goal)
            assert abs(v - direct(path @ beta, f, kind, goal)) < 1e-13
            np.testing.assert_allclose(np.add.reduceat(d, ptr[:-1]), 0.0, atol=1e-13)

            def fun(z, instance=f, method=kind, aim=goal):
                return loss(z, path, instance, method, aim, 0.003)

            _, g = fun(beta)
            for move in np.eye(5):
                step = move * 1e-5
                num = (fun(beta + step)[0] - fun(beta - step)[0]) / 2e-5
                assert abs(g @ move - num) < 1e-9
            a, b = f.reward(path @ beta * 10000, kind, goal)
            assert np.isfinite(a) and np.isfinite(b).all()
