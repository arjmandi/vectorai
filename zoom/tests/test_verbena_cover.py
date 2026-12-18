import random
from itertools import product

import numpy as np

from src.native import extension
from src.verbena import UNIT, atoms, dice, solver
from src.verbena_cover import project, solve
from src.verbena_limit import ceiling, certified, required, ticket
from src.verbena_order import Menu


def powerset(ids):
    for flags in product((False, True), repeat=len(ids)):
        yield {j for j, t in zip(ids, flags, strict=True) if t}


def test_layer_prices_equal_exhaustive_search_under_large_cap():
    rng = random.Random(741)
    count = 0
    for _ in range(120):
        n = (3, 4, 3)
        table = {}
        ids = tuple(
            tuple(table.setdefault(rng.randrange(30), len(table)) for _ in range(s)) for s in n
        )
        val = tuple(rng.randrange(1, 602) for _ in table)
        edges = tuple(
            [[rng.randrange(2) for _ in range(b)] for _ in range(a)]
            for a, b in zip(n, n[1:], strict=False)
        )
        edges[0][0][0] = edges[1][0][0] = True
        w = tuple(tuple(rng.randint(1, 21) for _ in range(s)) for s in n)
        m = Menu(ids, edges, w, val).verify()
        replies = [tuple(rng.choices(range(5), k=rng.randrange(9))) for _ in table]
        code = {}
        bags = [frozenset(atoms(a, code)) for a in replies]
        ok, k, *_ = certified(m, bags, set(range(len(bags))))
        assert ok
        paid = required(m, bags, m.path(k))
        lim = ceiling(m, tuple(k), [[dice(a, b) for b in bags] for a in bags])
        for h, row in enumerate(ids):
            costs = []
            for more in powerset(set(row) - paid):
                o = solver(w, edges)
                for j, u in enumerate(row):
                    if u in more or u in paid:
                        o.observe(h, j, list(bags[u]))
                _, upper = o.bounds(h, k[h], True)
                if all(t is None or t >= u for t, u in zip(lim[h], upper, strict=True)):
                    costs.append(ticket(more, val))
            exact = np.min(costs, axis=0)
            for budget in (1, 1000):
                r = project(m, bags, k, h, lim, paid, val, budget)
                assert np.all(r[:, 0] <= exact) and np.all(r[:, 1] >= exact)
                if budget == 1000:
                    assert np.array_equal(exact, r[:, 0]) and np.array_equal(exact, r[:, 1])
            count += len(costs)

        c, t, a, b, *_ = solve(m, replies, k, 1000)
        for extra in powerset(set(range(len(bags))) - paid):
            subset = extra | paid
            if certified(m, bags, subset)[0]:
                x, y = ticket(subset, val)
                assert x >= max(c, a) and y >= max(t, b)
    assert count > 360


def test_lazy_generation_finds_real_worst_cases_for_incomplete_ballots():
    rng = random.Random(16734)
    c = extension("verbena_cover")
    checks = 0
    for _ in range(180):
        n = 6
        cap = 4
        weights = [rng.randint(1, 5) for _ in range(n)]
        cost = [rng.randint(1, 128) for _ in range(n)]
        bags = [rng.sample(range(8), rng.randrange(cap + 1)) for _ in range(n)]
        known = [True] + [False] * (n - 1)
        ballots = solver((weights, [1], [1]), ([[1]] * n, [[1]]), cap)
        for j, r in enumerate(bags):
            ballots.observe(0, j, r)
        _, gaps = ballots.bounds(0, 0, True)
        limits = [q + rng.randrange(4) * UNIT // 2 for q in gaps]
        result = c.cover(weights, list(range(n)), cost, bags, known, 0, limits, cap, 10000)
        options = []
        for more in powerset(range(1, n)):
            z = solver((weights, [1], [1]), ([[1]] * n, [[1]]), cap)
            for j in more | {0}:
                z.observe(0, j, bags[j])
            _, values = z.bounds(0, 0, True)
            if all(a <= b for a, b in zip(values, limits, strict=True)):
                options.append(ticket(more, cost))
        actual = np.min(options, axis=0)
        assert np.array_equal(actual, np.asarray(result)[:, 0])
        assert np.array_equal(actual, np.asarray(result)[:, 1])
        checks += sum(out[3] for out in result)
    assert checks > 0
