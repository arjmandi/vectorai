import numpy as np

from src.clover import Policy
from src.clover_grade import aggregate
from src.myrtle_grade import METHODS, comparisons, transitions


def sample():
    rows = []
    for p in (1, 2, 3):
        for slot, k in enumerate(("yes", "Yes", "no", "don't know")):
            rows.append(
                dict(PassageID=p, PassageEditID=slot, QuestionID=1, sentence2="Question", label=k)
            )
    v = np.zeros((len(rows), 4, 4), "i")
    v[:, :, 2] = np.tile([0, 0, 1, 2], 3)[:, None]
    v[:, 1, 2] = 0
    v[:, 2, 1] = v[:, 2, 2]
    return rows, v


def test_changes():
    raw, v = sample()
    cells = transitions(raw, v)
    for t in cells:
        assert t["correct"] + t["failed"] + t["right_change_only"] == t["n"]

    def cell(e, name, w, s):
        return next(
            t
            for t in cells
            if t["name"] == name and t["width"] == w and t["should_change"] == s and t["edit"] == e
        )

    assert cell("scope", "joint", 224, 1)["correct"] == 3
    assert cell("scope", "joint", 48, 1)["failed"] == 3
    assert cell("paraphrase", "ordinary", 48, 0)["correct"] == 3


def test_worst_width_and_through_comparisons():
    raw, v = sample()
    d = aggregate(raw, v)
    p = [Policy("past", "copy", "x", "y", "z", 1)]
    past = aggregate(raw, v[:, :, :1])
    out = comparisons([(METHODS, d), (p, past)], draws=101)
    subset = [k for k in out if k["target"] == "joint" and k["against"] == "all"]
    report = {k["width"]: k for k in subset if k["metric"] == "available"}
    assert report[112]["delta"] == 0 and report[224]["lo"] == 100
    assert report["worst"]["hi"] == 0 and np.isclose(report["mean"]["delta"], 100 / 3)
    assert report["worst"]["controls"] == 4
    assert next(k for k in subset if k["metric"] == "quartets_through")["mine"] == 0
