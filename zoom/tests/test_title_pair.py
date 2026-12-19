from fractions import Fraction
from itertools import combinations, product

import numpy as np
import pytest

from src.title_pair import ceiling, compare, evaluate


def test_exact_order_and_tie():
    p = compare([3, 5, 6, 8], [3, 1, 2, 8])
    assert p.frontier.tolist() == [4, 4, 3, 3, 3]
    assert p.outcome[0].tolist() == [1, 2, 2, 0]
    assert p.outcome[-1, -1] == 1
    assert compare([Fraction(2**54 + 1, 2**54)], [1]).outcome[0, 0] == 2


def test_envelope_is_exact_relaxation_including_conflicting_ties():
    rng = np.random.default_rng(9074)
    for _ in range(50):
        counts = tuple(rng.integers(1, 6, size=4))
        pairs = {}
        for a, b in combinations(range(4), 2):
            x = rng.integers(-2, 5, counts[a])
            y = rng.integers(-2, 5, counts[b])
            p = compare(x, y)
            pairs[a, b] = p
            for i, j in product(range(len(x) + 1), range(len(y) + 1)):
                legal = any((x >= t).sum() >= i and (y <= t).sum() >= j for t in range(-3, 6))
                assert legal == (p.frontier[i] >= j)
        truth = max(
            sum(v)
            for v in product(*(range(k + 1) for k in counts))
            if all(p.frontier[v[a]] >= v[b] for (a, b), p in pairs.items())
        )
        assert truth == ceiling(counts, pairs)


def test_offset_and_length_invariance():
    owner = np.repeat(np.arange(4), [2, 3, 4, 5])
    lengths = np.arange(1, len(owner) + 1)
    rng = np.random.default_rng(57311)
    table = rng.integers(-2, 6, (len(owner), 4))
    altered = table + rng.integers(-3, 25, (1, 4)) + rng.integers(-3, 11, (len(owner), 1))
    first, a, _ = evaluate(table, owner, np.ones_like(owner))
    second, b, _ = evaluate(altered * lengths[:, None], owner, lengths)
    for key in ("average", "pooled", "offset_bound", "pairs"):
        assert first[key] == second[key]
    for key in a:
        np.testing.assert_array_equal(a[key].outcome, b[key].outcome)
        np.testing.assert_array_equal(a[key].frontier, b[key].frontier)
    for offset in product(range(-3, 4), repeat=4):
        assert np.sum((table + offset).argmax(1) == owner) <= first["offset_bound"]


def test_bootstrap_weight_is_the_product_of_question_multiplicities():
    groups = [2, 3, 4, 3]
    owner = np.repeat(np.arange(4), groups)
    rng = np.random.default_rng(781)
    x = rng.integers(-2, 4, size=(len(owner), 4)).astype("d")
    repetitions = [rng.multinomial(n, np.full(n, 1 / n), size=20) for n in groups]
    obs, _, boot = evaluate(x, owner, np.ones_like(owner), repetitions)
    assert 0 < obs["average"] < 1
    for i, row in enumerate(np.hstack(repetitions)):
        t = np.repeat(np.arange(len(owner)), row)
        truth, _, _ = evaluate(x[t], owner[t], np.ones_like(owner))
        assert np.isclose(truth["average"], boot[i], rtol=0, atol=1e-14)


def test_blind_constant_and_reversal():
    owner = np.arange(4)
    count = np.ones(4, dtype=int)
    dummy = np.tile([7, 0, 1, 4], (4, 1))
    for sign, target, bound in ((0, 0.5, 4), (1, 1.0, 4), (-1, 0.0, 1)):
        z, _, _ = evaluate(dummy + sign * np.eye(4), owner, count)
        assert z["first"] == 1 and z["average"] == target and z["offset_bound"] == bound
    with pytest.raises(ValueError):
        evaluate(dummy, owner, 0 * count)
