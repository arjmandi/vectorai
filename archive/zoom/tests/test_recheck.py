from itertools import product

import numpy as np
import pytest

from src.recheck import (
    SCALE,
    Plan,
    Probe,
    Screen,
    classes,
    opening_cost,
    orders,
    resolution,
    scores,
)
from src.recheck_run import serve
from src.recovery import Context


def fixture(seed=0, n=17):
    gen = np.random.default_rng(seed)
    length = gen.integers(10, 620, (n, 8))
    b = gen.integers(0, 7, length.shape)
    p = gen.normal(size=(n, 8, 6))
    p[:, :, 0] = b
    p[:, :, 1] = b + 1
    a = dict(
        prior=gen.normal(size=(n, 8)),
        head=p,
        lengths=length,
        question=gen.integers(1, 31, n),
        lead=gen.integers(1000, 2500, n),
        initial=b + 2500,
        last=b + 2500,
        starts=b,
        ends=b + 1,
    )
    c = Context(a)
    y = gen.normal(size=(n, 17))
    y[:, :2] = [1, 3]
    f = gen.normal(size=(n, 8, 5))
    f[:, :, :2] = [1, 3]
    f[gen.random((n, 8)) < 0.5, :2] = [0, 2]
    return a, c, y, f, gen


def test_value_of_last_observation():
    # Exhaust all empirical laws of 16 trials on four cells, including exact ties.
    law = np.array([x for x in product(range(17), repeat=4) if sum(x) == 16]) / 16
    for a, b in [(1, 1), (1, 5), (21, 3), (0, 1), (1, 0)]:
        for mode in [True, False]:
            take, value = resolution(law, a, b, mode)
            w, d, r, _ = law.T
            before = np.where(take, r * b, w * a)
            full = a * (w + d) + b * r
            if mode:
                np.testing.assert_array_equal(before, np.maximum(w * a, r * b))
                np.testing.assert_array_equal(value, a * d + np.minimum(a * w, b * r))
            else:
                np.testing.assert_array_equal(np.where(take, r, w), np.maximum(w, r))
            np.testing.assert_array_equal(value, full - before)


@pytest.mark.parametrize("seed", range(12))
def test_exact_purchase(seed):
    g = np.random.default_rng(seed)
    c = g.integers(1, 384, size=(2, 8))
    v = g.uniform(0, 63, size=(2, 8))
    first = g.integers(0, 8, 2)
    cap = int(g.integers(0, c.sum() + 1))
    actions = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
    for f in [first, None]:
        x = orders(v, c, cap, f)
        vv = np.rint(v * SCALE).astype(int)
        points = actions @ vv.T
        price = actions @ c.T
        ok = price[:, 0, None] + price[None, :, 1] <= cap
        if f is not None:
            ok &= (actions[:, f[0]] | ~actions.any(1))[:, None]
            ok &= (actions[:, f[1]] | ~actions.any(1))[None, :]
        assert vv[x].sum() == np.max((points[:, 0, None] + points[None, :, 1])[ok])


def test_agreement_identity_for_every_subset_and_order():
    # Four sources, all rankings with possible ties, all first choices and both quote cases.
    for a, same in product(range(4), [True, False]):
        score = np.array(list(product(range(3), repeat=4)), float)
        winner = score.argmax(1)
        initial = (winner == a) & same
        for ids in range(16):
            mask = (ids >> np.arange(4)) & 1
            added = initial | (mask[winner] > 0)
            response = np.where(mask, score, -np.inf).argmax(1)
            if mask[a] or not ids:
                np.testing.assert_array_equal(added, response == winner if ids else initial)
                continue
            state = classes(a, same, winner, response)
            for pick in [True, False]:
                actual = response == winner if pick else initial
                excess = state == (0 if pick else 2)
                np.testing.assert_array_equal(actual.astype(int) + excess, added)


@pytest.mark.parametrize("seed", range(40))
def test_access(seed):
    a, c, y, f, g = fixture(seed)
    probe = Probe("local", 48, 7 if seed % 3 else 12)
    mode = ("paired", "last", "score", "free")[seed % 4]
    plan = Plan(
        probe,
        "need",
        mode,
        int(g.integers(98, 420)),
        int(g.choice([0, 3, 7, 31])),
        66 if mode == "last" else 100,
    )
    seen = np.zeros_like(c.full, bool)
    reads = []

    def small(i, j, p):
        assert np.array_equal(i, c.r) and np.array_equal(j, c.first) and p == probe and not reads
        reads.append(len(i))
        return y, opening_cost(c, probe)

    def full(i, j):
        assert reads and not np.any(seen[i, j]) and len(np.unique(8 * i + j)) == len(i)
        seen[i, j] = True
        reads.append(len(i))
        return f[i, j], c.full[i, j]

    def deal(x, task):
        assert len(reads) == 1
        assert np.isfinite(x.inputs()).all()
        return g.uniform(size=c.full.shape)

    def comp(t):
        assert len(reads) == 2 and np.isfinite(t).all()
        return g.dirichlet(np.ones(4), len(t))

    sold = serve(a, plan, small, full, deal, comp, block=6)
    assert np.array_equal(seen, sold.visited) and len(reads) == sold.rounds
    if mode == "paired":
        assert np.all(seen[c.r, c.first] | ~seen.any(1))
    if mode == "last":
        assert np.array_equal(seen[c.r, c.first], sold.late)
    else:
        assert not sold.late.any()
    np.testing.assert_array_equal(
        sold.layers, probe.depth * opening_cost(c, probe) + 12 * (seen * c.full).sum(1)
    )
    for k in range(0, c.n, 6):
        group = slice(k, k + 6)
        assert sold.layers[group].sum() <= len(c.r[group]) * plan.cap * 12
    expected = np.where(seen, scores(a["prior"], f), -np.inf).argmax(1)
    paid = seen[c.r, c.first]
    np.testing.assert_array_equal(sold.pick[paid], expected[paid])
    retrieved = seen[c.r, sold.pick]
    np.testing.assert_array_equal(sold.full_read, retrieved)
    assert (sold.pick[~retrieved] == c.first[~retrieved]).all()
    np.testing.assert_array_equal(
        sold.quote, np.where(retrieved[:, None], f[c.r, sold.pick, :2], y[:, :2])
    )


def test_paid_boundaries():
    a, c, y, f, g = fixture()
    plan = Plan(Probe("decay", 48, 12), "path", "paired", 120)
    screen = Screen(c, plan.probe, y)
    blind = screen.inputs(True)
    y[:, 2:] += 10
    other = Screen(c, plan.probe, y)
    np.testing.assert_array_equal(blind, other.inputs(True))
    assert not np.array_equal(screen.inputs(), other.inputs())

    def error(*args):
        raise AssertionError("Should not purchase")

    with pytest.raises(ArithmeticError):
        serve(a, Plan(plan.probe, "need", "free", 1), error, error, error)
    with pytest.raises(ValueError):
        serve(a, plan, lambda i, j, p: (y, screen.opening + 1), error, error)
    with pytest.raises(ValueError):
        serve(
            a,
            plan,
            lambda i, j, p: (y, screen.opening),
            error,
            lambda x, t: np.full((c.n, 8), np.nan),
        )
    with pytest.raises(ValueError):
        serve(
            a,
            plan,
            lambda i, j, p: (y, screen.opening),
            lambda i, j: (f[i, j], c.full[i, j] - 1),
            lambda x, t: np.ones((c.n, 8)),
        )
    with pytest.raises(ValueError):
        resolution(np.array([[0.2, 0.3, 0.2, -0.1]]), 1, 1)
    with pytest.raises(ValueError):
        orders(np.ones((2, 8)), np.ones((2, 8)), 4)
    with pytest.raises(ValueError):
        Probe("original", 48, 7)
