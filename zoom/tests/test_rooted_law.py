from itertools import combinations
from math import comb

import numpy as np
import pytest

from src.rooted_features import PAIRS
from src.rooted_law import ALPHA, elementary, likelihood, mix, posterior, prefixes, weights
from src.rooted_value import bounds, charged, one_exchange


def truth(s, p, logits, R, T):
    """Independent enumeration. Generate full k-subsets, then replace the tail law."""
    n = logits.shape[1]
    total = np.zeros((8, 5))
    answer = {}
    for k in range(5):
        sets = list(combinations(range(n + 3), k))
        z = sum(np.exp(s[list(a)].sum() / R) for a in sets)
        for a in sets:
            m = sum(1 << j for j in a if j < 3)
            total[m, k] += np.exp(s[list(a)].sum() / R) / z
    for (h, k), prob in zip(PAIRS, p, strict=True):
        for m in range(8):
            t = k - m.bit_count()
            if t < 0:
                continue
            sets = list(combinations(range(n), t))
            z = sum(np.exp(logits[m, list(a)].sum() / T) for a in sets)
            for a in sets:
                key = (m, h, a)
                answer[key] = prob * total[m, k] * np.exp(logits[m, list(a)].sum() / T) / z
    return total, answer


def rewards(table, selected):
    result = np.zeros((8, 2))
    match = set(selected)
    for (m, h, k), p in table.items():
        seen = m.bit_count() + len(match.intersection(k))
        result[m, 0] += p * (seen == h)
        result[m, 1] += p * seen / h
    return result


@pytest.mark.parametrize("seed", range(9))
def test_law_against_independent_set_enumeration(seed):
    rng = np.random.default_rng(seed)
    n = 4 + seed % 3
    s = rng.normal(size=(1, n + 3)) * (seed % 4)
    h = rng.dirichlet(np.ones(len(PAIRS)), size=1)
    if seed % 3 == 2:
        h[:] = 0.0
        h[0, PAIRS.index((4, 4))] = 1.0
    v = rng.normal(size=(1, 8, n)) * (seed % 4)
    R, T = 0.7, 1.3
    law = posterior(s, h, v, R, T)
    p, q = truth(s[0], h[0], v[0], R, T)
    assert sum(q.values()) == pytest.approx(1)
    np.testing.assert_allclose(prefixes(s, R)[0], p, atol=2e-14)
    np.testing.assert_allclose(
        law.mass[0], [sum(z for (m, _, _), z in q.items() if m == i) for i in range(8)], atol=1e-14
    )
    greedy = law.blind(n)
    assert np.unique(greedy).size == n
    for j in range(1, n):
        options = list(combinations(range(n), j))
        true = np.stack([rewards(q, list(a)) for a in options])
        util = true[:, :, 0] + ALPHA * true[:, :, 1]
        scores = util.sum(1)
        for i, a in enumerate(options):
            calculated = np.array(law.totals(np.array(a)[None, :]))[:, 0]
            np.testing.assert_allclose(calculated, true[i].sum(0), atol=3e-14)
        info = util.max(0).sum() - scores.max()
        plan = law.given[0, :, :j]
        rich = np.array([util[options.index(tuple(sorted(a))), m] for m, a in enumerate(plan)])
        np.testing.assert_allclose(rich, util.max(0), atol=3e-14)
        actual = greedy[:, :j]
        deployed = scores[options.index(tuple(sorted(actual[0])))]
        prev = set(actual[0, :-1])
        assert deployed == pytest.approx(
            max(scores[i] for i, a in enumerate(options) if prev.issubset(a))
        )
        result = bounds(law, actual)
        assert 0 <= result["lower"][0] <= info + 2e-13
        assert info <= result["upper"][0] + 2e-13
        assert result["upper"][0] == pytest.approx(util.max(0).sum() - deployed)
        assert result["balance"][0] < 1e-13


def test_certain_one_missing_paragraph_makes_slot_bound_exact():
    rng = np.random.default_rng(413)
    # Condition on two visible. A known first position can instead be misses or multiple hits.
    # Directly restrict the completion reward to singletons, keeping additive coverage.
    s = rng.normal(size=(6, 10))
    p = rng.dirichlet(np.ones(14), size=6)
    v = rng.normal(size=(6, 8, 7))
    law = posterior(s, p, v, 1, 1)
    law.c[:, :, 2:] = 0
    for r in range(1, 7):
        result = bounds(law, law.blind(r))
        np.testing.assert_allclose(result["lower"], result["upper"], atol=4e-15)
    assert np.max(result["lower"]) > 0


@pytest.mark.parametrize("scale", [0.01, 1.0, 4.0, 11.0])
def test_mixed_queries_and_counts(scale):
    rng = np.random.default_rng(23)
    n = 5
    s = np.clip(rng.normal(size=(n, 512)) * scale, -22.0, 22.0)
    p = rng.dirichlet(np.ones(14), size=n)
    v = np.clip(rng.normal(size=(n, 8, 509)) * scale, -22.0, 22.0)
    law = posterior(s, p, v, 0.65, 0.65)
    a, allm = law.propose(v, 29)
    for plan in a.values():
        assert plan.shape == (n, 29)
        assert np.all(np.diff(np.sort(plan, axis=1), axis=1) > 0)
    np.testing.assert_array_equal(allm, law.given[:, :, :29])
    alone = posterior(s[2:3], p[2:3], v[2:3], 0.65, 0.65)
    np.testing.assert_array_equal(law.blind(29)[2], alone.blind(29)[0])
    for r in [5, 13, 29]:
        stats = bounds(law, a["blind"][:, :r])
        assert np.all(stats["slots"] <= stats["upper"] + 1e-10)
    np.testing.assert_array_equal(mix(s, v, 0), np.broadcast_to(s[:, None, 3:], v.shape))
    np.testing.assert_allclose(mix(s, v[:, 0], 1), v[:, 0], atol=1e-14)


@pytest.mark.parametrize("k", range(5))
def test_fixed_count_and_uninformative_scores(k):
    s = np.ones((1, 10))
    logits = np.ones((1, 8, 7))
    p = np.zeros((1, 14))
    p[0, PAIRS.index((4, k))] = 1
    law = posterior(s, p, logits, 1, 1)
    assert law.first[0] == pytest.approx(3 * k / 40)
    np.testing.assert_allclose(law.point.sum(1), k / 40)
    np.testing.assert_allclose(elementary(s), [[comb(10, i) for i in range(5)]])
    assert likelihood(s, np.arange(10)[None, :] < k, 1)[0] == pytest.approx(np.log(comb(10, k)))
    assert np.max(bounds(law, np.array([[2, 3, 4]]))["upper"]) == pytest.approx(0.0, abs=1e-14)


def test_tied_top_set_gets_common_credit():
    t = np.array([[[0, 1], [1, 0], [1, 2], [0, 2]]])
    assert one_exchange(t, np.array([[3.0, 2.0, 4.0, 0.0]]))[0] == pytest.approx(4.0)


def test_slot_charges_for_each_possible_omission():
    w = np.array([[[2.0, 4.0, 7.0, 6.0, 3.0]]])
    b = np.array([[[1.0]]])
    c = np.array([[[0.0, 0.5, 0.1, 0.2, 0.04]]])
    get = charged(w, b, c)
    for n in range(6):
        for subset in combinations(range(5), n):
            v = w.copy()
            v[..., list(subset)] = 1
            gap = ((elementary(w) - elementary(v)) * c).sum()
            assert get[..., list(subset)].sum() <= gap + 1e-10


@pytest.mark.parametrize("invalid", [-10, -0.1, 0, np.inf, np.nan])
def test_invalid_temperature(invalid):
    with pytest.raises(ValueError):
        weights(np.ones((2, 6)), invalid)
