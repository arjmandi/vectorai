from itertools import product

import numpy as np
import pytest

from src.claim_mask import Requirements
from src.show_evidence import AUX, DIRECT, add_best, render, solve_chain


@pytest.mark.parametrize("seed", range(77))
def test_direct_against_enumeration(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(1, 11))
    credits = g.normal(1, 1, n)
    costs = g.integers(1, 31, n)
    locks = g.integers(-1, 2, n)
    must = costs[locks == 1].sum()
    a = np.array(list(product([True, False], repeat=n)))
    valid = (a[:, locks != 0] == (locks[locks != 0] == 1)).all(1)
    caps = must + np.arange(117)
    score, mask = add_best(credits, costs, caps, locks)
    ref = np.full(caps[-1] + 1, -np.inf)
    ok = valid & (a @ costs <= caps[-1])
    np.maximum.at(ref, (a @ costs)[ok], (a @ credits)[ok])
    np.testing.assert_allclose(np.maximum.accumulate(ref)[caps], score, atol=1.0e-14)
    np.testing.assert_allclose(mask @ credits, score, atol=1.0e-14)
    assert np.all(mask @ costs <= caps)
    assert np.all(mask[:, locks != 0] == (locks[locks != 0] == 1))
    if must > 0:
        with pytest.raises(ValueError):
            add_best(credits, costs, [must - 1], locks)


@pytest.mark.parametrize("seed", range(65))
def test_same_three_algorithms_and_nesting(seed):
    g = np.random.default_rng(seed + 401)
    n = int(g.integers(2, 34))
    p = g.uniform(1e-4, 0.93, n)
    q = g.uniform(p, 0.999, n)
    cost = g.integers(1, 27, n)
    model = Requirements(p, q, cost)
    probs = model.marginal()
    raw = np.log(probs)
    caps = [1, 8, 35, 100, 280]
    for method in ["chain", "chain_single", "chain_reverse"]:
        got = [
            solve_chain(p, q, cost, caps, method, which)
            for which in ["envelope", "gap", "auto", "all"]
        ]
        for x in got[1:]:
            np.testing.assert_allclose(model.evidence(got[0]), model.evidence(x), atol=1.0e-12)
    for rule in (*DIRECT, *AUX, "price", "chain"):
        x = render(rule, p, q, probs, raw, cost, caps)
        if not rule.endswith("_single"):
            assert np.all(x[:-1] <= x[1:])
        assert np.all(x @ cost <= caps)
    same = Requirements(probs, probs, cost)
    for name in ("", "_single", "_reverse"):
        direct = render("independent" + name, p, q, probs, raw, cost, caps)
        law = render("chain" + name, probs, probs, probs, raw, cost, caps)
        np.testing.assert_allclose(same.evidence(direct), same.evidence(law), atol=1e-12)


def test_hard_optima_can_require_withdrawal():
    p = np.array([0.6, 0.3, 0.3])
    c = np.array([2, 1, 1])
    both = render("chain_single", p, p, p, p, c, [1, 2])
    assert both[0, 0] == 0 and both[1, 0] == 1 and both[1, 1:].sum() == 0
    protected = render("chain", p, p, p, p, c, [1, 2])
    assert protected[1, 1:].all() and not protected[1, 0]
    with pytest.raises(ValueError):
        render("unwanted", p, p, p, p, c, [1, 2])
