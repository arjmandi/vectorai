"""Checks for the retrospective review. Synthetic examples never enter the evidence."""

import numpy as np
import pytest

from experiments.lineage import score_pair
from src.lineage import best, by_article, crossover, mixture_curve, opportunities


def test_response_energy_must_be_combined_before_normalizing():
    # Normalizing errors at each strength and then mixing could reverse the decision.
    a = np.array([4.0, 100.0])
    b = np.array([9.0, 80.0])
    rate = float(crossover(*(a - b)))
    assert rate == 0.2
    mix = np.array([1 - rate, rate])
    power = np.array([100.0, 500.0])
    assert np.isclose(np.sqrt((mix @ a) / (mix @ power)), np.sqrt((mix @ b) / (mix @ power)))
    assert not np.isclose(mix @ np.sqrt(a / power), mix @ np.sqrt(b / power))


def test_endpoint_tie_and_parallel_lines():
    a = crossover([0, 1, 2, 0, 1, -3], [1, 0, 2, 0, 3, 5])
    np.testing.assert_allclose(a, [0, 1, np.nan, np.nan, np.nan, 3 / 8], equal_nan=True)
    with pytest.raises(ValueError):
        crossover([np.nan], [1])


def test_every_failure_is_counted_once():
    groups = [np.repeat(np.arange(6)[None, :, None] < k, 3, axis=2) for k in range(1, 6)]
    for row in opportunities(*groups):
        assert row["n"] == 6 and list(row.values())[2:] == [1] * 6
    with pytest.raises(ValueError, match="Non-nested"):
        opportunities(groups[1], groups[0], *groups[2:])


def test_select_fastest_eligible_competitor_inside_each_draw():
    # Queue is never a competitor. Under strict parity rival 2 or the reference wins.
    q = np.array(
        [
            [[0.8, 0.8], [0.79, 0.8], [0.9, 0.9], [0.8, 0.8]],
            [[0.8, 0.7], [0.9, 0.7], [0.8, 0.7], [0.8, 0.8]],
        ]
    )
    ok, picked, ratio = best([1, 2, 3, 7], q, 0)
    assert list(ok) == [True, False]
    assert list(picked) == [2, 3]
    assert list(ratio) == [3, 7]
    assert list(best([1, 2, 3, 7], q, 0.01)[1]) == [1, 3]


def test_repeated_delivery_is_one_question_not_a_second_sample():
    row = dict(
        panel="p",
        method="x",
        article=0,
        rep=1,
        n=2,
        n_late=0,
        n_hard=1,
        f1=0.3,
        source=1,
        late=0,
        hard=0.3,
    )
    repeat = dict(row, rep=2)
    rival = dict(row, method="y")
    a = by_article([row, repeat, rival], "p", ["x", "y"])
    assert a.shape == (1, 2, 8) and a[0, 0, 0] == 2
    for v in (row, dict(repeat, f1=1.2), dict(repeat, article=2)):
        with pytest.raises(ValueError):
            by_article([row, v, rival], "p", ["x", "y"])


def test_best_mixture_can_skip_middle_depth_or_save_unused_work():
    y = np.array([[0, 0.2, 1], [1, 0.1, 0.5], [0, 1, 0]])
    eq, cap = mixture_curve(y, np.array([1.0, 1.0, 0.5]))
    np.testing.assert_allclose(eq, [0.5, 0.75, 0.5])
    np.testing.assert_allclose(cap, [0.5, 1, 0.5])


def test_score_pair_checks_joint_discordances():
    a = dict(n=97, correct=41)
    ref = dict(wins=0, losses=0, lo=0, hi=0, delta=0)
    assert score_pair(a, a, ref)["gain"] == 0
    with pytest.raises(ValueError):
        score_pair(a, dict(n=97, correct=42), ref)
