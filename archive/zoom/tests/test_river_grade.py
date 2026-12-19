import numpy as np
import pytest

from experiments.river_grade import compare, summaries
from src.rapid_grade import FIELDS
from src.rapid_service import BM, FULL
from src.rapid_service import VARIABLE as OTHER
from src.river import ANCHOR, STATIC, VARIABLE
from src.river_service import options


def test_matched_and_paired():
    menu = options(VARIABLE[:2], OTHER[0])
    names = list(menu)
    rng = np.random.default_rng(501)
    x = rng.uniform(0.5, 1, (19, len(names), len(FIELDS)))
    x[:, names.index(BM.name)] = 0.00001
    x[:, names.index(STATIC.name)] = 0.00002
    x[:, names.index(ANCHOR.name)] = 0.6
    x[:, names.index(VARIABLE[0].name)] = 0.7
    x[:, names.index(FULL.name)] = 0.8
    results, matched = compare(menu, VARIABLE[0], x, 500)
    assert len(results) == 30
    assert len(matched) == 12
    assert all(r["feasible"] == 500 for r in matched)
    assert results[0]["metric"] == "hit"
    assert results[0]["estimate"] == pytest.approx(-0.1)
    assert results[2]["metric"] == "seconds"
    assert results[2]["estimate"] == pytest.approx(8 / 7)
    for r in matched:
        i = FIELDS.index(r["quality"])
        a, b = [x[:, names.index(r[k]), i].mean() for k in ("left", "right")]
        assert r["matched"] == pytest.approx(a + (b - a) * r["share"])


def test_separate_editions_joint_work():
    y = np.array([35, 37, 39])
    data = np.zeros((3, 1, len(FIELDS)))
    data[2, 0, :2] = 1.0
    data[:, 0, 3] = [8, 8, 1]
    t = np.repeat(data[:, :, 3][:, None], 2, axis=1)
    all_, four, no_duplicate = summaries(y, data, np.array([4, 4, 2]), t, {STATIC.name: STATIC})
    assert all_["works"] == 2 and all_["n"] == 3 and all_["hit"] == 0.5
    assert all_["seconds"] == 4.5 and all_["request_time"] == 17 / 3
    assert four["works"] == 1 and four["n"] == 2 and four["hit"] == 0
    assert no_duplicate["works"] == 2 and no_duplicate["n"] == 2
