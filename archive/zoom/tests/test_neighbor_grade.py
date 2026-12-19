from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from src.last import CUTS, extend
from src.neighbor_grade import effects, envelope, prefix_points, preserve


@pytest.mark.parametrize("seed", range(16))
def test_lottery_oracle(seed):
    rng = np.random.default_rng(seed)
    n = 20
    # Deliberately include dominated and tied points.
    points = [(str(i), int(rng.integers(0, n + 1)), int(rng.integers(0, 200))) for i in range(13)]
    points += [("end", n, 160)]
    for target in range(n + 1):
        ref = min(c for _, h, c in points if h >= target)
        expected = Fraction(ref)
        for (_, a, b), (_, u, v) in combinations(sorted(points, key=lambda x: x[1]), 2):
            if a < target < u:
                expected = min(expected, b + (v - b) * Fraction(target - a, u - a))
        result = envelope(points, target, n)
        assert result["expected"] >= target
        assert result["minimum"] == pytest.approx(float(expected / n))
        assert result["fixed"] == pytest.approx(ref / n)


def test_weighted_prefix():
    widths = ([19, 1, 7, 9, 10], [0, 2, 2, 3, 7, 9, 6], [1, 1, 0, 0, 1, 1])
    lasts = np.array([3, 5, 6])
    charge = np.zeros(7, int)
    for w in widths:
        charge[: len(w)] += w
    points = prefix_points(lasts, charge * 32, 3)
    for key, n, cost in points:
        m = int(key.split("_")[1])
        assert cost == sum(sum(x[:m]) for x in widths) * 32
        assert n == np.sum(lasts <= m)


def test_lottery_checks():
    with pytest.raises(ValueError):
        envelope([("tiny", 0, 10)], 5, 5)
    with pytest.raises(ValueError):
        envelope([("tiny", 5, -1)], 2, 5)
    with pytest.raises(ValueError):
        prefix_points(np.array([1]), np.array([2]), 3)


def test_nested_addresses():
    rng = np.random.default_rng(42)
    short = np.stack([rng.choice(42, 8, replace=False) for _ in range(125)])
    long = np.stack([rng.choice(42, 32, replace=False) for _ in range(125)])
    expected = np.stack([extend(a, b) for a, b in zip(short, long, strict=True)])
    np.testing.assert_array_equal(preserve(short, long), expected)


@pytest.mark.parametrize("unit", ["title", "question"])
def test_study_weights(unit):
    books = np.array([25, 25, 35, 37, 37])
    live = [
        dict(
            pairs=np.full(5, k),
            full_pairs=np.full(5, 3 * k),
            complete=np.array([0, 0, 1, 1, 1]),
            full=np.zeros(5),
            joint=np.ones(5, bool),
        )
        for k in CUTS
    ]
    band = [dict(pairs=np.full(5, 2 * k)) for k in CUTS]
    rank = [dict(pairs=np.full(5, k)) for k in CUTS]
    table = effects(books, live, band, rank, unit, draws=301)
    assert len(table) == 12
    lookup = {r["metric"]: r["estimate"] for r in table}
    assert lookup["joint"] == 1
    assert lookup["complete8"] == pytest.approx(0.5 if unit == "title" else 0.6)
    for k in CUTS:
        assert lookup[f"prefix{k}"] == 3
        assert lookup[f"band{k}"] == 2
        assert lookup[f"rank{k}"] == 1
