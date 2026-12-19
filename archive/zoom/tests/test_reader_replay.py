import csv
import gzip
from pathlib import Path

import pytest

from experiments.reader_replay import compare, count, load, records, verify
from src.beacon_stats import METRICS


def test_io(tmp_path: Path):
    with gzip.open(tmp_path / "trial_articles.csv.gz", "wt") as f:
        f.write("panel,method,article,n,reads\npart1,a,7,17,6\n")
    d = load("trial", tmp_path)
    assert d["a"][0]["n"] == 17 and d["a"][0]["article"] == 7
    a = [{"case": "a", "lo": 0.21}]
    with (tmp_path / "sum.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=a[0].keys())
        w.writeheader()
        w.writerows(a)
    out = records("sum", tmp_path)
    assert compare(out, a) == 1
    for other in ([], [{"lo": 0.21}], [{"case": "b", "lo": 0.21}], [{"case": "a", "lo": 0.22}]):
        with pytest.raises(ValueError):
            compare(out, other)


def test_count():
    assert count("10000.0") == count("10000") == 10000
    for v in ("1.42", "-100", "inf", "NaN"):
        with pytest.raises(ValueError):
            count(v)


def test_rollup():
    groups = ["part1", "part2", "part3"]
    a = [
        dict(
            panel=p,
            method="a",
            article=0,
            n=10000,
            n_late=50,
            n_hard=20,
            **dict.fromkeys(METRICS, 0.0),
        )
        for p in groups
    ]
    rows = []
    for p, multiplier in zip([*groups, "pooled"], (1, 1, 1, 3), strict=True):
        r = dict(
            panel=p,
            method="a",
            n=multiplier * 10000,
            late_n=multiplier * 50,
            hard_n=multiplier * 20,
            **dict.fromkeys(METRICS, 0.0),
            **{"buy" + str(k): 0 for k in range(9)},
        )
        rows.append(dict(r, buy0=multiplier * 10000))
    assert verify({"a": a}, rows) == 4
    for key in ("n", "f1", "late_n", "hard_n", "buy4"):
        changed = [dict(t) for t in rows]
        changed[0][key] += 1
        with pytest.raises(ValueError):
            verify({"a": a}, changed)
