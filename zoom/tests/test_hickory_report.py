import numpy as np
import pytest

from experiments.edit_build import Record
from experiments.hickory_grade import KEYS, METRICS, measure
from experiments.hickory_report import CONTROLS, intervals, panel_report
from experiments.ladder_views import Sheet
from src.edit_graph import Paths
from src.overview import tokens
from src.quotations import protect


@pytest.mark.parametrize("seed", range(7))
def test_paired(seed):
    rng = np.random.default_rng(seed)
    scores = rng.random((15, 5, 3))
    raw, ci = intervals(scores, seed, 317)
    picks = np.random.default_rng(seed).integers(15, size=(317, 15))
    brute = np.quantile(raw[picks].mean(1), [0.005, 0.025, 0.975, 0.995], axis=0)
    np.testing.assert_allclose(ci, brute, atol=1.0e-14)
    np.testing.assert_allclose(raw[:, :, 1:], scores[:, :1] - scores[:, 1:])
    np.testing.assert_allclose(raw[:, :, 0], raw[:, :, 1:].mean(-1), atol=1.0e-14)


@pytest.mark.parametrize("bad", [True, False])
@pytest.mark.parametrize("semantic", [True, False])
@pytest.mark.parametrize("panel", ["main", "transfer", "remaining"])
def test_joint_test(bad, semantic, panel):
    names = ["primary", *CONTROLS, "other"]
    x = np.zeros((25, len(names), len(METRICS)))
    x[:, 0, :3] = 0.8
    if bad:
        x[:, 1, 2] = 0.81
    y = np.zeros((25, len(names), 3), int)
    results, tests = panel_report(panel, names, x, y, semantic, 42, 46)
    assert len(results) == len(names)
    assert len(tests) == 4 * (len(names) - 1)
    assert results[0]["same"] == 25
    assert np.isclose(results[0]["macro"], 0.8 if semantic else 80)
    if panel == "main" and not semantic:
        assert sum(t["adjusted"] for t in tests) == 5
        assert sum(int(t["passed"] or 0) for t in tests) == 5 - int(bad)
    else:
        assert not any(t["adjusted"] for t in tests)


def specimen():
    text = "Our new method cuts the price of reading."
    words = [text.split()]
    group = protect(words)
    terms = [tuple(tokens(w)) for w in words[0]] + [()]
    doc = Sheet(
        "p",
        0,
        "u",
        np.array([0]),
        group,
        [text],
        np.array([0]),
        words,
        terms,
        np.ones(len(terms)),
        None,
        None,
    )
    view = tuple(group.positions)
    views = [[view] for _ in range(3)]
    joint = np.ones((1, 1), bool)
    record = Record("p", 0, "u", {}, Paths(joint, joint), [], views)
    ref = {"targets": [text] * 3, "body": text}
    prior = {("p", "u", k): np.ones(3) for k in KEYS}
    return doc, record, ref, {"primary": (0, 0, 0)}, prior


def test_reconstruct_and_compare():
    doc, row, ref, paths, prior = specimen()
    choices, values, words = measure(doc, row, ref, paths, prior)
    assert choices == [(0, 0, 0)] * 3
    assert list(values[0][:4]) == [1.0, 1.0, 1.0, 0]
    assert words["primary"] == ref["targets"]
    assert prior == {}


def test_missing_original():
    doc, row, ref, paths, prior = specimen()
    ref["body"] = "."
    with pytest.raises(ArithmeticError):
        measure(doc, row, ref, paths, prior)


def test_wrong_decision():
    doc, row, ref, paths, prior = specimen()
    with pytest.raises(ValueError):
        measure(doc, row, ref, {"primary": (-1, 0, 0)}, prior)


def test_wrong_control():
    doc, row, ref, paths, prior = specimen()
    prior["p", "u", "oracle"] = np.zeros(3)
    with pytest.raises(ArithmeticError):
        measure(doc, row, ref, paths, prior)
