"""The winning rival is reselected inside every paired resample, for both losses."""

import numpy as np
import pytest

pytest.importorskip("mlx.core")
from number_report import AIMS, ALL, FAMILY, PRIMARY, checks


def test_reselection_and_error_orientation():
    stats = {a: {m: {k: np.full(11, 10.0) for k in PRIMARY} for m in ALL} for a in AIMS}
    for a in AIMS:
        stats[a]["teacher"]["both"][:] = 100.0
        stats[a]["prior"]["both"][::2] = 11.0
        stats[a]["stack"]["both"][1::2] = 11.0
        stats[a]["prior"]["rrse"][:] = 9.0
    stats["digits"]["field"]["both"][:] = 12.0
    stats["digits"]["field"]["rrse"][:] = 8.0
    report = list(checks(stats))
    assert 2 * len(report) == FAMILY == 42
    for row in report:
        if row["metric"] in ("rrse", "both"):
            expected = {"base": -1.0, "digits": 1.0, "field_change": 2.0}[row["scope"]]
            assert row["gain"] == row["lo"] == row["hi"] == expected
            assert row["rival"] != "teacher"
