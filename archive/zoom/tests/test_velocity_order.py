from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from src.velocity_fit import Offers
from src.velocity_order import Counts, at_risk, cap_for, crossing, envelope, verify
from src.velocity_risk import errors, stream


def naive(scores, prediction, truth, cap, x):
    missed = count = 0
    for i, row in enumerate(scores):
        if count == cap:
            break
        for j, value in enumerate(row):
            if value >= x:
                missed += int(prediction[i, j] != truth[i])
                count += 1
                break
    return missed


def check_cost(scores, guess, truth, cap):
    z = envelope(scores, guess, truth, cap)
    assert np.isneginf(z[cap:]).all()
    assert not np.any(z[:-1] < z[1:])
    brute = 0
    for x in sorted(set(scores.flatten()), reverse=True):
        brute = max(brute, naive(scores, guess, truth, cap, x))
        assert np.count_nonzero(z >= x) == brute


def test_exact_two_by_two():
    for q in product(range(2), repeat=4):
        for v in product(range(2), repeat=4):
            scores = np.array(q).reshape(2, 2)
            guess = np.array(v).reshape(2, 2)
            for cap in range(3):
                check_cost(scores, guess, np.zeros(2), cap)


@pytest.mark.parametrize("seed", range(18))
def test_ties_and_replacements(seed):
    rng = np.random.default_rng(seed)
    n = seed + 1
    tree = Counts(n)
    rows = [None] * n
    for _ in range(80):
        i = int(rng.integers(n))
        rows[i] = bool(rng.integers(2))
        tree.change(i, rows[i])
        active = [v for v in rows if v is not None]
        for k in range(n + 1):
            assert tree.count(k) == sum(active[:k])
    scores = rng.integers(-15, 15, (n, 10))
    guess = rng.integers(4, size=scores.shape)
    truth = rng.integers(4, size=n)
    for k in range(n + 1):
        check_cost(scores, guess, truth, k)


@pytest.mark.parametrize("seed", range(48))
def test_every_held_out_story(seed):
    rng = np.random.default_rng(seed)
    population = []
    m = 2 + seed % 9
    for _ in range(m):
        n = int(rng.integers(1, 21))
        score = rng.integers(8, size=(n, 8))
        y = rng.integers(4, size=n)
        q = np.where(rng.random((n, 8)) < (seed + 1) / 50, (y[:, None] + 1) % 4, y[:, None])
        population.append((Offers(np.zeros((n, 8, 4)), score, q), y))
    alpha = [0.01, 0.1, 0.25, 0.5]
    total = {}
    for i, (q, y) in enumerate(population):
        n = len(y)
        basis = population[:i] + population[i + 1 :]
        tables = at_risk(basis, alpha)
        for risk in alpha:
            for x in range(9):
                orig, whole, tight = [tables[k][risk].charge(x) for k in ("any", "first", "prefix")]
                assert tight <= whole <= orig
            for kind, v in tables.items():
                for fraction in (0, 0.5, 1):
                    at = stream(v[risk], q.scores, fraction)
                    verify(q.scores, at)
                    j = np.flatnonzero(at < q.scores.shape[1])
                    wrong = int(np.sum(q.selected[j, at[j]] != y[j]))
                    assert len(j) <= cap_for(n, m - 1, risk)
                    key = (kind, fraction, risk)
                    total[key] = total.get(key, 0) + Fraction(wrong, n)
    for (_, _, risk), actual in total.items():
        assert actual <= m * Fraction(str(risk))


def test_two_incompatible_errors():
    scores = np.array([[2, 3], [2, 2]])
    selected = np.array([[1, 0], [0, 0]])
    truth = [1, 1]
    assert (errors(scores, selected, truth) >= 2).sum() == 2
    assert (envelope(scores, selected, truth) >= 2).sum() == 1
    assert crossing(scores, 2, 2).tolist() == [0, 0]
    assert crossing(scores, 2, 1).tolist() == [0, 2]
    with pytest.raises(ArithmeticError):
        verify(scores, [1, 0])
    with pytest.raises(ValueError):
        verify(scores, [3, 0])
    with pytest.raises(ValueError):
        envelope(scores, selected, truth, 3)
    with pytest.raises(ValueError):
        envelope(scores.astype(float) * np.inf, selected, truth)
    with pytest.raises(ValueError):
        cap_for(1, 0, 0.05)
    with pytest.raises(ValueError):
        at_risk([], [0.5])
    with pytest.raises(ValueError):
        Counts(2).count(-1)
    with pytest.raises(IndexError):
        Counts(2).change(2, False)
    assert cap_for(10, 59, 0.01) == 6
