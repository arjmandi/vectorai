import numpy as np

from experiments.oregano_grade import calibration, cuts
from src.oregano_answer import TAGS
from src.oregano_stats import CHOICE, MAIN, comparison, rows


def test_tied_thresholds_and_no_correct_reply():
    m = len(TAGS)
    d = dict(scores=np.zeros((887, m, 2)), sizes=np.ones((887, m), int))
    d["scores"][:, 0, 0] = np.log(0.8)
    d["scores"][2:, 0, 0] = np.log(0.1)
    r = np.zeros((887, m, 5), bool)
    r[0, 0, 0] = True
    threshold = cuts(d, r, 1)
    assert np.isclose(threshold[0, 0], np.log(0.8))
    assert threshold[0, 1] == 0.0 and (threshold[1:] > 100.0).all()
    z = calibration("val", d, r, dict(flags=np.zeros(887, bool)))
    assert (
        z[0]["n"] == 887
        and z[0]["correct"] == 1
        and np.isclose(z[0]["mean_score"], (2 * 0.8 + 885 * 0.1) / 887)
    )
    assert all(x["n"] > 0 for x in z)


def test_separate_competitor_on_each_width_and_minimum():
    for ans, i in ((True, MAIN), (False, CHOICE)):
        t, groups = comparison(ans)
        assert t["primary"] == i and all(i not in v for v in groups.values())
    x = np.array([[[1, 0, 1], [0, 1, 1], [1, 1, 0]]] * 5)
    out = rows(
        "val", np.ones(5, dtype=int), list("abc"), 16, x, {"test": 2}, {"sample": [0, 1]}, "text"
    )
    assert [r["width"] for r in out] == ["48", "112", "224", "mean", "fixed", "minimum"]
    assert out[0]["leader"] == "a" and out[1]["leader"] == "b"
    assert np.isclose(out[-1]["delta"], -100) and np.isclose(out[-1]["hi"], -100)
    assert np.isclose(out[-2]["delta"], 0) and np.isclose(out[-3]["delta"], -100 / 3)
