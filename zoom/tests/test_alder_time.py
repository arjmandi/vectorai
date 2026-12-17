import numpy as np
import pytest

from experiments.alder_time import BINS, KINDS, REPS, report, schedule


def fixture():
    keys = ["a", "b"]
    rows = [
        dict(
            repeat=h,
            method=keys[k],
            bins=m,
            slot=s,
            solver=name,
            decisions=200,
            seconds=(h + 1) * [1.2, 0.6, 0.2][KINDS.index(name)],
        )
        for h, k, m, s, name in schedule(len(keys))
    ]
    return rows, keys, {(k, m): 200 for k in keys for m in BINS}


def test_paired_ratios():
    rows, names, counts = fixture()
    assert len(rows) == len(names) * len(BINS) * len(KINDS) * REPS
    out = list(report(rows, names, counts))
    assert len(out) == len(names) * len(BINS) * len(KINDS)
    for i, r in enumerate(out):
        assert np.isclose(r["ratio"], [0.5, 1, 3][i % 3])
        assert r["reference"] == "merge" and np.isclose(r["paired_min"], r["paired_max"])


@pytest.mark.parametrize(
    "key", ["repeat", "method", "bins", "slot", "solver", "decisions", "seconds"]
)
def test_broken_time_table(key):
    rows, names, counts = fixture()
    rows[-1][key] = -10
    with pytest.raises(ValueError):
        list(report(rows, names, counts))
