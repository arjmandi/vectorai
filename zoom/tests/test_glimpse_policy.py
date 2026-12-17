import numpy as np
import pytest

from experiments.glimpse_score import observations
from src.glimpse import prepare
from src.glimpse_policy import Panel, analyze, envelope
from src.glimpse_read import CAPS, STAGES


def setup(chosen=None):
    rng = np.random.default_rng(42)
    model = {
        mode + str(i): rng.normal(size=(len(CAPS), 2, b - a))
        for mode, (a, b) in STAGES.items()
        for i in range(3)
    }
    book = prepare(
        ["forest brook fish bridge sea", "warm brook noted today"],
        lambda d: np.full((len(d.keys), 2), [0.25, 0.04]),
    )
    prompts = ["bridge", "fish " + "today " * 231, "warm " * 37]
    row = []
    for bid in ("14", "16"):
        row += observations("val", bid, book, prompts, np.array([0, 0, 1]), model, chosen)
    return row


def test_workflow():
    p = Panel.load(setup())
    choices, tables = analyze(p, "val")
    assert len(choices["stops"]) == 8 and sum(x["chosen"] for x in tables["grid"]) == 8
    test = Panel.load(setup(choices["models"]))
    same, report = analyze(test, "test", choices)
    assert same == choices
    for a, b in zip(report["adaptive"], tables["adaptive"], strict=True):
        assert a["top"] == b["top"] and a["words"] == b["words"]
    assert np.array_equal(test.locate("history", 2, -1.0), [0, 4, 1] * 2)
    assert np.array_equal(test.locate("history", 2, 0.0), [0, 2, 1] * 2)
    np.testing.assert_array_equal(p.weights[0], [0.25, 0.25, 0.5, 0, 0, 0])
    with pytest.raises(ValueError):
        Panel.load(setup()[1:])


def test_tight_envelope():
    rows = [
        dict(method=str(i), cap=i, words=w, top=s)
        for i, (w, s) in enumerate([(10, 0.35), (20, 0.45), (40, 0.80), (45, 0.74)])
    ]
    answer = envelope(rows, 20)
    assert np.isclose(answer["score"], 0.5)
    assert answer["shorter"] == "0" and answer["longer"] == "2"
    assert np.isclose(answer["mix"], 1 / 3.0)
    assert envelope(rows, 53)["score"] == 0.80
    with pytest.raises(ValueError):
        envelope(rows, 9)
