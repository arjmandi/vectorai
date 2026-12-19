import numpy as np
import pytest

pytest.importorskip("torch")

from experiments.echo_grade import MAIN, REF, masks, paired, score


def test_two_families_of_equal_total_weight():
    ids = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 3])
    kinds = np.array(
        [
            "edit",
            "human_rewrite_1",
            "grammar",
            "other",
            "edit",
            "other",
            "other",
            "edit",
            "other",
            "other",
        ]
    )
    eligible = np.array([1, 1, 0, 1], bool)
    different = np.ones(len(ids), bool)
    different[3] = False
    unique = np.ones(len(ids), bool)
    unique[6] = False
    panels, kept = masks(ids, kinds, eligible, different, unique)
    assert kept.tolist() == [True, True, False, False]
    w = panels["balanced"]
    assert np.allclose(w, [0.5, 0.25, 0.25, 0, 0.5, 0.5, 0, 0, 0, 0])
    data = {name: np.zeros((10, 2)) for name in (MAIN, *REF)}
    data[MAIN][0] = 1
    data[MAIN][5] = 1
    data[REF[0]][2] = 1
    result = paired(data, ids, w, np.array([0, 1]), [0, 0], draws=25)
    diffs = {x["reference"]: x for x in result if x["primary"]}
    assert len(diffs) == 6
    assert diffs[REF[0]]["value"] == 0.5
    assert diffs[REF[0]]["difference"] == 0.375
    assert diffs[REF[0]]["adjusted_low"] == 0.375


def test_simple_grade():
    a = score("A cat", "cat", "horse", "project")
    assert a[:5] == (1, 1, 0, 1, 0)
    b = score("no", "yes", "no", "copy")
    assert b[-1] == 1 and b[0] == 0
