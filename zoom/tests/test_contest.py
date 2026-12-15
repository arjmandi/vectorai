from functools import lru_cache
from itertools import product

import numpy as np
import pytest

from src.contest import Discrete, group, visit


def tree(score, p, a, fee, seen, kind):
    """Enumerate all atoms and every next decision with no use of prefix summaries."""
    m, h = score.shape

    @lru_cache(None)
    def solve(state, depth):
        which = [i for i, x in enumerate(state) if x is None]
        utility = np.zeros(m)
        for draw in product(range(h), repeat=len(which)):
            t = list(state)
            probability = 1.0
            correct = np.ones(m)
            for i, j in zip(which, draw, strict=True):
                t[i] = score[i, j]
                probability *= p[i, j]
                if p[i, j]:
                    correct[i] = a[i, j] / p[i, j]
            winner = np.argmax(t)
            utility[winner] += probability * correct[winner]
        check = np.full(m, -np.inf)
        if depth:
            for i in which:
                value = -fee[i]
                for j in range(h):
                    x = list(state)
                    x[i] = score[i, j]
                    value += p[i, j] * solve(tuple(x), depth - 1)[0]
                check[i] = value
        return max(utility.max(), check.max()), utility, check

    return solve(
        tuple(None if np.isnan(v) else v for v in seen), {"one": 1, "optimal": m, "stop": 0}[kind]
    )


@pytest.mark.parametrize("seed", range(200))
def test_exact_inspection(seed):
    rng = np.random.default_rng(seed)
    m = rng.integers(1, 5)
    h = rng.integers(1, 4)
    t = rng.integers(0, 5, (m, h)).astype(float) if seed % 3 else rng.normal(size=(m, h))
    p = rng.integers(0, 4, (m, h))
    p[:, 0] += 1
    p = p / p.sum(1, keepdims=True)
    a = p * rng.integers(0, 5, (m, h)) / 4
    fee = rng.random(m) * 0.3
    known = rng.integers(-1, 6, m).astype(float)
    known[rng.random(m) < 0.67] = np.nan
    law = Discrete(t[None], p[None], a[None])
    for kind in ("optimal", "one", "stop"):
        v, stay, more = tree(t, p, a, fee, known, kind)
        action, value, a1, a2 = law.choose(fee[None], known[None], kind)
        np.testing.assert_allclose(value, [[stay.max(), v]], atol=2e-12, rtol=0.0)
        np.testing.assert_allclose(a2[0], more, atol=2e-12, rtol=0.0)
        np.testing.assert_allclose(np.maximum(a1[0], 0.0), stay, atol=2e-12, rtol=0.0)
        stop, inspect = action[0]
        np.testing.assert_allclose(
            v, stay[stop] if inspect == -1 else more[inspect], atol=2e-12, rtol=0.0
        )


def test_one_step_can_be_too_short():
    t = np.array([[[1.0, 3.0, 3.0], [0, 2, 4]]])
    p = np.array([[[0.5, 0.5, 0], [0.25, 0.5, 0.25]]])
    law = Discrete(t, p, p)
    f = np.full((1, 2), 0.26)
    z = np.full((1, 2), np.nan)
    act, y, _, _ = law.choose(f, z, "optimal")
    assert act[0, 1] == 1 and np.isclose(y[0, 1], 0.61)
    act, y, _, q = law.choose(f, z, "one")
    assert act[0, 1] < 0 and np.isclose(y[0, 1], 0.50)
    np.testing.assert_allclose(q, 0.49)
    for value, expected in [(0, [1]), (2, [1, 0]), (4, [1])]:
        bought = []

        def ask(i, j, bought=bought, value=value):
            bought.extend(j.tolist())
            return np.where(j, value, 1)

        plan = visit(law, f, ask)
        assert bought == expected
        assert plan.positions[0] == int(value != 0)


@pytest.mark.parametrize("seed", range(44))
def test_numerical_invariants(seed):
    rng = np.random.default_rng(seed)
    prob = rng.dirichlet(np.ones(48), size=(2, 4)).reshape(2, 4, 16, 3)
    t = np.sort(rng.normal(size=16))
    base = rng.random((2, 4))
    old = -1
    for b in (1, 2, 4, 8, 16):
        law = group(t, prob, base, b, 0.5)
        np.testing.assert_allclose(law.weights.sum(-1), 1)
        np.testing.assert_allclose(law.marks.sum(-1), (prob[..., 2] + 0.5 * prob[..., 1]).sum(-1))
        np.testing.assert_allclose(
            (law.scores * law.weights).sum(-1), base + 1.5 * (prob.sum(-1) * t).sum(-1)
        )
        for fee in (0.0, 0.1, 0.3, 1.0):
            a, c, _, _ = law.choose(np.full((2, 4), fee), np.full((2, 4), np.nan))
            if fee == 0:
                np.testing.assert_allclose(c[:, 1], 1.0)
            else:
                assert np.all(c[:, 1] <= old + 1e-12)
            if fee == 1:
                assert (a[:, 1] == -1).all()
            old = c[:, 1]


def test_reject():
    p = np.ones((1, 1, 1))
    for a, b in [(p * 0.99, p * 0.2), (p, p * 1.1), (p, p * np.nan)]:
        with pytest.raises(ValueError):
            Discrete(p, a, b).choose(np.zeros((1, 1)), np.full((1, 1), np.nan))
    with pytest.raises(ValueError):
        visit(Discrete(p, p, p * 0), np.zeros((1, 1)), lambda i, j: np.full(len(i), np.nan))
