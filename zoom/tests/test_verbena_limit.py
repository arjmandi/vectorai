import random
from itertools import combinations

from src.verbena import atoms
from src.verbena_limit import Cover, certified, prices, ticket
from src.verbena_order import Menu


def subsets(n):
    for k in range(n + 1):
        for u in combinations(range(n), k):
            yield set(u)


def test_demand_bound_is_exact_for_count_and_safe_for_price():
    rng = random.Random(8261)
    for _ in range(120):
        n = 8
        cost = [rng.randrange(1, 317) for _ in range(n)]
        gain = {j: rng.randrange(0, 2000) for j in range(n)}
        demand = {j: rng.randrange(-3, 7900) for j in range(n)}
        rule = Cover(gain, cost)
        x, y = rule.optional(demand)
        feasible = []
        for s in subsets(n):
            credit = sum(gain[i] for i in s)
            if all(j in s or credit >= a for j, a in demand.items()):
                feasible.append(ticket(s, cost))
        assert x == min(c for c, _ in feasible)
        assert y <= min(c for _, c in feasible)


def test_every_proposed_bound_is_valid_even_with_shared_prompts():
    rng = random.Random(73491)
    tested = 0
    for _ in range(130):
        sizes = (2, 3, 2)
        edges = [
            [[bool(rng.randrange(2)) for _ in range(b)] for _ in range(a)]
            for a, b in zip(sizes, sizes[1:], strict=False)
        ]
        edges[0][0][0] = edges[1][0][0] = True
        groups = {}
        ids = tuple(
            tuple(groups.setdefault(rng.randrange(18), len(groups)) for _ in range(k))
            for k in sizes
        )
        price = tuple(rng.randrange(1, 500) for _ in groups)
        weights = tuple(tuple(rng.randint(1, 22) for _ in range(k)) for k in sizes)
        menu = Menu(ids, edges, weights, price).verify()
        replies = [tuple(rng.choices(range(5), k=rng.randrange(8))) for _ in groups]
        code = {}
        bags = [atoms(row, code) for row in replies]
        ok, home, *_ = certified(menu, bags, set(range(len(price))))
        assert ok
        out = prices(menu, replies, home)
        base = menu.path(home)
        intersection = set(range(len(price)))
        for paid in subsets(len(price)):
            if not base <= paid:
                continue
            stable, p, *_ = certified(menu, bags, paid)
            if stable:
                assert p == home
                tested += 1
                intersection &= paid
                x, y = ticket(paid, price)
                assert all(a <= x and b <= y for a, b in out)
        assert ticket(intersection, price) == out[1]
    assert tested > 130
