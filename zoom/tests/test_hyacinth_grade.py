import numpy as np
import pytest

from src.hyacinth_grade import METHODS, compare


def test_strongest_each_width_has_another_average_than_any_single_policy():
    a = np.zeros((12, len(METHODS), 4), dtype=int)
    a[:, -1] = 6
    a[:, METHODS.index("forced"), 0] = 6
    a[:, METHODS.index("order"), 1] = 6
    a[:, METHODS.index("greedy"), 2] = 6
    a[:, METHODS.index("joint")] = 5
    rows = {
        r["level"]: r for r in compare(a) if r["subject"] == "joint" and r["against"] == "direct"
    }
    assert rows["average"]["rival"] == 216 and rows["average"]["mine"] == 180
    assert rows["all_three"]["rival"] == 0 and rows["all_three"]["mine"] == 60
    assert rows["average"]["sim_hi"] < 0


def test_total_success_cannot_exceed_any_component():
    a = np.zeros((12, len(METHODS), 4), dtype=int)
    a[:, -1] = 6
    a[0, 0, 3] = 1
    with pytest.raises(ValueError):
        compare(a)


def test_nonuniform_precise_resampling_reselects_the_leader():
    a = np.full((12, len(METHODS), 4), 3, dtype=int)
    a[:, -1] = 6
    a[:6, METHODS.index("forced")] = 0
    a[6:, METHODS.index("forced")] = 6
    a[:6, METHODS.index("greedy")] = 6
    a[6:, METHODS.index("greedy")] = 0
    row = next(
        r
        for r in compare(a)
        if r["subject"] == "joint" and r["against"] == "direct" and r["level"] == "48"
    )
    assert row["delta"] == row["hi"] == row["positive"] == 0 and row["lo"] < 0
