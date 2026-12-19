from itertools import product

import numpy as np
import pytest

from src.ladder import Aim, Lens, Proposal, Quote, evaluate, ladder, plan


def options(goal):
    free = goal.group.positions
    good = {}
    for mask in product([False, True], repeat=len(free)):
        p = tuple(free[list(mask)])
        if len(p) > goal.cap or goal.group.scope.omitted(p):
            continue
        quotes = goal.group.quote(p)
        if len(quotes) > goal.aim.runs or any(x.stop - x.start < goal.aim.least for x in quotes):
            continue
        assert sum(x.stop - x.start for x in quotes) == len(p)
        value = sum(goal.site[i] for i in p) + sum(
            goal.edge[i] for i, j in zip(p, p[1:], strict=False) if j == i + 1
        )
        good[p] = (value - goal.aim.fee * len(quotes)) / (len(p) + goal.aim.target)
        assert np.isclose(good[p], goal.value(p))
    return good


@pytest.mark.parametrize("seed", range(125))
def test_upper_lower_constraints(seed):
    r = np.random.default_rng(seed)
    n = 1 + seed % 9
    split = sorted([0, *r.choice(np.arange(1, n), min(n - 1, seed % 4), replace=False), n])
    group = Proposal.build(np.diff(split), r.random(n) < 0.27)
    cap = sorted(r.integers(0, n + 2, size=3))
    cfg = Lens(
        tuple(Aim(1 + k, 1 + seed % 3, 1 + k, r.random() * 2, 0.13, 0.37, 0.5) for k in range(3))
    )
    raw = r.random((n, 3, 4))
    if seed % 4 == 0:
        raw = np.round(raw)
    goals = cfg.goals(group, raw, cap)
    tab = list(map(options, goals))
    free = ladder(goals, "free")
    np.testing.assert_allclose(evaluate(goals, free), [max(v.values()) for v in tab], atol=1.0e-9)
    weights = r.uniform(0.2, 2.0, 3)
    path, stats = plan(goals, 1, weights)
    assert stats["free"] == free
    scores = evaluate(goals, path)
    assert all(frozenset(path[j]) <= frozenset(path[j + 1]) for j in (0, 1))
    for mode in ("ascend", "center", "descend"):
        alternative = ladder(goals, mode)
        assert alternative == stats[mode]
        assert scores @ weights >= evaluate(goals, alternative) @ weights - 1.0e-8
        a, b, c = alternative
        selected = goals[1].solve(a, c)
        assert selected in tab[1]
        constrained = max(q for x, q in tab[1].items() if set(a) <= set(x) <= set(c))
        assert np.isclose(tab[1][selected], constrained)
    best = -np.inf
    for b, score in tab[1].items():
        left = max(q for a, q in tab[0].items() if set(a) <= set(b))
        right = max(q for c, q in tab[2].items() if set(b) <= set(c))
        best = max(best, np.array([left, score, right]) @ weights)
    assert scores @ weights <= best + 1.0e-9
    assert best <= stats["bound"] @ weights + 1.0e-9


def test_interior_and_cross_sentence():
    p = Proposal.build(np.array([4, 3]), np.array([False, True, False, False, False, False, False]))
    assert p.quote([1, 2, 3, 5, 6]) == [Quote(0, 1, 4), Quote(1, 0, 2)]
    assert p.scope.omitted([2, 3, 5]) and not p.scope.omitted([1, 2, 3, 5])
    for seq in ([0, 0], [5, 4], [4], [-1], [8]):
        with pytest.raises(ValueError):
            p.quote(seq)
    goal = p.level(np.ones((7, 4)), Aim(3, 1, 5, 0, 0, 0), 7)
    with pytest.raises(ValueError):
        goal.solve([1, 2], [5, 6])
    with pytest.raises(ValueError):
        plan((goal, goal, goal), weights=(1.0, 0.0, 1.0))


@pytest.mark.parametrize("seed", range(12))
def test_exchange_solution(seed):
    torch = pytest.importorskip("torch")
    from experiments.ladder_learn import Sensor, evolve

    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(3, 13, 5, generator=gen, dtype=torch.float64)
    a = torch.randn(3, 13, 1, generator=gen, dtype=torch.float64).exp()
    g = torch.randint(5, (3, 13), generator=gen)
    mask = torch.rand(3, 13, generator=gen) > 0.2
    t = 1.1
    answer = evolve(z, a, g, mask, t)
    for k in range(3):
        q = mask[k]
        local = g[k, q]
        rate = a[k, q]
        adj = (local[:, None] == local[None, :]).double() * rate.T
        P = adj / adj.sum(1, keepdim=True)
        reference = torch.matrix_exp(t * (P - torch.eye(len(P)))) @ z[k, q]
        torch.testing.assert_close(answer[k, q], reference)
        assert torch.all(answer[k, ~q] == 0)
        torch.testing.assert_close(rate.T @ answer[k, q], rate.T @ z[k, q])
    net = Sensor(5, "flow").eval()
    pred = net(z.float(), mask, g)
    revised = z.float()
    revised[~mask] = 999
    torch.testing.assert_close(net(revised, mask, g)[mask], pred[mask])
    # Document offsets matter. Changing one article has no effect on another.
    revised[0] *= -10
    torch.testing.assert_close(net(revised, mask, g)[1:], pred[1:])
    if seed == 0:
        pred[mask].sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
