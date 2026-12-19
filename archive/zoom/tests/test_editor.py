from itertools import product

import numpy as np
import pytest

from experiments.accounts_data import labels
from experiments.accounts_metrics import calc
from experiments.accounts_oracle import Bound
from src.accounts import Account
from src.editing import Editor

pytest.importorskip("pybind11")
pytest.importorskip("nltk")


@pytest.mark.parametrize("seed", range(28))
def test_joint_ceiling(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 6

    def terms():
        return " ".join(
            rng.choice(
                ["here", "29", "2", "news", "part", "source", "quite"], size=rng.integers(1, 8)
            )
        )

    doc = Account.parse("\n".join(terms() for j in range(n)))
    a, b = sorted(map(int, rng.integers(1, 20, 2)))
    x, y = Bound(doc, terms(), a), Bound(doc, terms(), b)
    values = []
    for s in product(range(3), repeat=n):
        u = np.array(s) == 2
        v = np.array(s) > 0
        if doc.words @ u <= a and doc.words @ v <= b:
            values.append(0.5 * (x.actual(np.flatnonzero(u)) + y.actual(np.flatnonzero(v))))
    for limit in [1, 1000]:
        info = x.pairs(y, limit, limit)
        assert info["lower"] <= max(values) + 1.0e-11
        assert info["upper"] >= max(values) - 1.0e-11
        if limit > 1:
            assert info["closed"]


@pytest.mark.parametrize("seed", range(18))
def test_reader_properties(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed * 3
    c = rng.integers(1, 85, n)
    pred = rng.standard_normal((n, 2, 6)) * 3
    decoder = Editor(c, pred, caps=(48, 144))
    for k in [
        "anchor",
        "hierarchy",
        "joint",
        "greedy",
        "lock",
        "front",
        "single",
        "lead",
        "independent",
        "free",
    ]:
        for method in ["none", "linked", "shuffle", "marginal"]:
            a, b = decoder.path(k, mix=0.4, scale=1.5, edge=0.5, link=method, weight=0.25)
            if k not in ["independent", "free"]:
                assert set(a) <= set(b)
            assert c[list(a)].sum() <= 48
            assert c[list(b)].sum() <= 144
            assert list(a) == sorted(set(a)) and list(b) == sorted(set(b))


def test_labels_and_phrases():
    doc = Account.parse("One two three. Four five. Six seven eight.")
    y = labels(doc, "two three six seven")
    assert y[:, 1].tolist() == [2, 0, 2]
    assert np.isnan(labels(doc, "")).all()


def test_metric_agreement():
    pytest.importorskip("rouge_score")
    from rouge_score.rouge_scorer import RougeScorer

    for target, pred in [
        ("Questions about reading while running", "Reading <run> was not questioned."),
        ("123-four-five, $150! 2026.", "2026, 123, four-five."),
        ("The city's open", ""),
        ("Parties agreed to a settlement", "We settle party's agreements."),
    ]:
        for i, stem in enumerate([False, True]):
            keys = ["rouge1", "rouge2", "rougeL"]
            values = RougeScorer(keys, use_stemmer=stem).score(target, pred)
            expected = [values[k].fmeasure for k in keys]
            np.testing.assert_allclose(
                calc(pred, target)[3 * i : 3 * i + 3], expected, atol=1.0e-13
            )
