from itertools import combinations

import numpy as np
import pytest

from experiments.occlusion_grade import POLICIES, contrasts, policy_id
from experiments.occlusion_support import ranking
from src.occlusion_limits import foresight, reads_needed


@pytest.mark.parametrize("seed", range(28))
def test_privileged(seed):
    rng = np.random.default_rng(seed)
    n = 8
    tp = rng.integers(0, 4, size=n)
    fp = rng.integers(0, 4, size=n)
    fn = rng.integers(0, 4, size=n)
    rows = dict(
        eligible=rng.random(n) < 0.9,
        reads=np.zeros(n, bool),
        truth=tp + fn,
        correct=tp,
        called=tp + fp,
        exact=(fp + fn) == 0,
    )
    ok = rows["eligible"]
    for frac in [0, 0.5, 1.0]:
        k = int(frac * ok.sum())
        r = foresight(rows, frac)
        answers = []
        for subset in combinations(np.flatnonzero(ok), k):
            fix = np.zeros(n, bool)
            fix[list(subset)] = True
            right = tp[ok].sum() + fn[fix].sum()
            required = (tp + fn)[ok].sum()
            preds = right + fp[ok & ~fix].sum()
            answers.append(
                [right / required, 2 * right / (required + preds), (fix | rows["exact"])[ok].mean()]
            )
        recall, quality, em = np.max(answers, 0)
        assert r["limit_f1"] == pytest.approx(quality)
        assert r["limit_recall"] == pytest.approx(recall)
        assert r["limit_em"] == pytest.approx(em)
        assert r["random_f1"] <= quality + 1e-12
        assert r["random_recall"] == pytest.approx(np.mean(answers, 0)[0])


def test_rate_and_ties():
    assert reads_needed(np.array([1, 1]), 20) == 1
    assert reads_needed(np.array([1, 1]), 19) == 2
    assert reads_needed(np.zeros(4, int), 0) == 0
    assert ranking(np.zeros(3), np.array([False, True, True])) == (False, True, 0.5)
    assert ranking(np.arange(3), np.array([True, False, False])) == (False, True, 1 / 3)


def test_paired_articles():
    model = np.array([[5, 10], [4, 10], [1, 10]], float)
    other = model.copy()
    other[:, 0] -= 1
    series = {policy_id(k): other for k in POLICIES}
    series[policy_id(POLICIES[0])] = model
    human = dict(predict_field=model, focus=other, drift=other)
    table = contrasts(series, human, draws=500)
    assert len(table) == 12
    for i in [0, 1, 2, 3, 4, 5, 10]:
        assert table[i]["lower"] == pytest.approx(0.1)
        assert table[i]["upper"] == pytest.approx(0.1)
    assert table[-1]["delta"] == 0
