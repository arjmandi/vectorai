from collections import Counter, defaultdict
from itertools import product
from math import exp

import numpy as np
import pytest

from src.enumeration import normalize
from src.membership import METHODS, endpoints, prices, solve, vocabulary


def choices(n, left=0):
    yield ()
    for i in range(left, n):
        for j in range(i + 1, n + 1):
            for more in choices(n, j):
                yield ((i, j), *more)


def label(words, pair):
    i, j = pair
    return normalize(" ".join(words[i:j]))


def listings(scores, words):
    groups = defaultdict(Counter)
    count = Counter()
    seen = Counter()
    single = Counter()
    z = 0.0
    for intervals in choices(len(words)):
        weight = exp(sum(scores[i, 0] + scores[j - 1, 1] for i, j in intervals))
        z += weight
        names = set()
        for pair in intervals:
            i, j = pair
            key = label(words, pair)
            single[pair] += weight
            count[key] += weight
            names.add(key)
            keep = [r for r in range(i, j) if normalize(words[r])]
            group = (keep[0], keep[-1]) if keep else (None, j)
            groups[key][group] += weight
        for key in names:
            seen[key] += weight
    expected = {}
    for key, n in seen.items():
        by_span = [v / z for p, v in single.items() if label(words, p) == key]
        by_core = np.array(list(groups[key].values())) / z
        expected[key] = [
            n / z,
            np.max(by_core),
            max(by_span),
            1 - np.prod(1 - by_core),
            count[key] / z,
            len(by_core),
            len(by_span),
        ]
    return z, expected, single


@pytest.mark.parametrize("seed", range(102))
def test_exact(seed):
    rng = np.random.default_rng(seed)
    n = seed % 7 + 1
    choices = (".", "the", "AB", "CD", "aB", "cd", "AB CD", "ab!")
    x = tuple(rng.choice(choices, size=n))
    raw = rng.normal(0.5, 2.0, size=(n, 2 + seed % 2))
    scores = endpoints(raw)
    z, expected, single = listings(scores, x)
    out = solve(scores, vocabulary(x), minimum=0.0, null_min=0.1)
    assert out.empty == pytest.approx(1.0 / z, abs=1e-14)
    assert out.logz == pytest.approx(np.log(z), abs=1e-12)
    names = [label(x, pair) for pair in out.spans]
    assert set(names) == set(expected)
    assert len(set(names)) == len(names)
    for name, pair, row in zip(names, out.spans, out.table, strict=True):
        np.testing.assert_allclose(row[:7], expected[name], rtol=2e-10, atol=1e-13)
        assert np.exp(row[7]) == pytest.approx(expected[name][4])
        assert single[tuple(pair)] / z == pytest.approx(expected[name][2])
    for h in (0.25, 1.0, 3.0):
        p, none = out.probabilities(null=h)
        expected = {k: v for k, v in expected.items()}
        assert none == pytest.approx(h / (h + z - 1))
        assert np.allclose(p, np.array([expected[k][0] for k in names]) * z / (h + z - 1))


@pytest.mark.parametrize("seed", range(60))
def test_pruned_decisions(seed):
    rng = np.random.default_rng(seed + 500)
    n = 1 + seed
    terms = [".", "", "is", "a", "Z", "u", "u!", "u z", "The", "x", "z"]
    words = tuple(rng.choice(terms, size=n))
    atoms = vocabulary(words)
    scores = endpoints(rng.normal(size=(n, 2 + seed % 2)), rng.choice([0.3, 0.8, 1, 4]), 0.2)
    f = float(rng.choice([0.03, 0.2, 0.4, 0.61]))
    sparse = solve(scores, atoms, f, 0.125)
    dense = solve(scores, atoms, f, 0.125, dense=True)
    full = solve(scores, atoms, 0.0, 0.125, dense=True)
    direct = solve(scores, atoms, f, 0.125, exact=False)
    assert dense.work["possible"] == dense.work["inspected"]
    assert sparse.work["inspected"] <= n + 2 * sparse.work["candidates"]
    np.testing.assert_array_equal(sparse.spans, dense.spans)
    np.testing.assert_array_equal(sparse.table, dense.table)
    np.testing.assert_array_equal(direct.table[:, 1:], dense.table[:, 1:])
    for method in METHODS:
        for h in (0.125, 0.7, 1.0, 2.5):
            plan = sparse.plan(method, h)
            ref = full.plan(method, h)
            for price in (f, f * 1.5, 0.88, 1.4):
                np.testing.assert_array_equal(
                    sparse.spans[plan.choose(price)], full.spans[ref.choose(price)]
                )
    with pytest.raises(ValueError):
        sparse.select(f - 0.001)
    with pytest.raises(ValueError):
        sparse.plan(null=0.12)


@pytest.mark.parametrize("n", range(8))
def test_price_optimal(n):
    rng = np.random.default_rng(116 + n)
    for _ in range(10):
        p = rng.random(n)
        empty = rng.random()
        field = prices(p, empty)
        past = set()
        for fee in np.linspace(1.1, 0.0, 13):
            selected = set(field.choose(fee))
            assert past <= selected
            past = selected
            got = sum(p[j] - fee for j in selected) if selected else empty - fee
            oracle = max(
                (
                    sum(p[j] - fee for j, ok in enumerate(subset) if ok)
                    if any(subset)
                    else empty - fee
                )
                for subset in product((False, True), repeat=n)
            )
            assert got == pytest.approx(oracle)


def test_none_is_not_empty_string():
    out = solve(np.zeros((2, 2)), vocabulary([".", "THE"]), 0)
    assert out.empty == pytest.approx(1 / 5)
    assert out.table.shape == (1, 8)
    np.testing.assert_allclose(out.table[0, :7], [0.8, 0.6, 0.4, 0.76, 1.0, 2, 3])
    x = prices([0.5, 0.5, 0.3], 0.75)
    assert not len(x.choose(0.275))
    assert len(x.choose(0.274)) == 3
    assert len(prices([0.1, 0.3], 0.299).choose(100)) == 1
    assert not len(prices([0.1, 0.3], 0.3).choose(1.0))


@pytest.mark.parametrize("length", [50, 500, 3000])
def test_long_run(length):
    scores = np.zeros((length, 2))
    for w in ("x", "."):
        row = solve(scores, vocabulary([w] * length), 0.5)
        assert len(row.spans)
        assert row.table[0, 0] > 0.999
        assert np.all(row.table[:, 0] >= row.table[:, 1] - 1e-7)
        assert row.work["inspected"] <= length + 2 * row.work["candidates"]


def test_bad_arguments():
    for s in (np.ones((0, 2)), np.ones((3, 1)), [[1, np.nan]]):
        with pytest.raises(ValueError):
            endpoints(s)
    for val in (0, -1, np.nan):
        with pytest.raises(ValueError):
            endpoints([[0, 0]], temperature=val)
    with pytest.raises(ValueError):
        solve([[2, 1]], vocabulary(["a", "b"]))
    with pytest.raises(ValueError):
        solve([[2, 1]], ([0, 1], [1]))
    with pytest.raises(ValueError):
        solve([[2, np.inf]], vocabulary(["a"]))
    with pytest.raises(ValueError):
        prices([1.5], 0)
