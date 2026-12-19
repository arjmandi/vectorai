"""Verify the public paired analysis for ties, transfer and unavailable controls."""

import numpy as np
import pytest

from experiments.vantage_report import (
    FIXED,
    GROUP,
    LIMIT,
    STOP,
    TRIALS,
    bands,
    comparisons,
    crossover,
    eligibility,
    fastest,
    paired,
    ratio,
    reshape,
    totals,
)


def article(i, n, d):
    for j, (mode, k) in enumerate(TRIALS):
        depth = LIMIT if k in FIXED else 36
        queue = mode == "queue"
        writer = 30 if depth == LIMIT else 35
        read = 10 + j if i == 0 else 30 - j
        yield dict(
            article=i,
            mode=mode,
            method=k,
            source="a" if i == 0 else "b",
            n=n,
            difficult=d,
            correct=n - 1,
            hard=d,
            fixed=0,
            lost=0,
            same=n,
            same_hard=d,
            moved=0,
            helped=0,
            hurt=0,
            length=123,
            tokens=1234,
            storage=123 * depth * 4096,
            layers=n * depth,
            calls=(n + GROUP - 1) // GROUP if queue else n,
            arithmetic=n * depth * 200,
            padding_bound=300,
            write_work=400,
            **{key: n if key == "at" + str(depth) else 0 for key in STOP},
            writer=writer,
            reader=read,
            total=writer + read,
        )


def test_tolerance_is_inclusive_and_joint():
    arr = dict(
        n=np.array([[200] * 4]),
        difficult=np.array([[100] * 4]),
        correct=np.array([[120, 118, 117, 129]]),
        hard=np.array([[50, 49, 51, 48]]),
        same=np.array([[200, 198, 198, 197]]),
    )
    record = eligibility(arr)
    assert record["human"].tolist() == [[True, True, False, False]]
    assert record["teacher"].tolist() == [[True, True, True, False]]
    arr["difficult"][:] = 0
    assert not eligibility(arr)["human"].any()


def test_reselection_and_self_exclusion():
    x = {"reader": np.asarray([[5, 2, 4, 1], [9, 9, 3, 1], [2, 1, 1, 0.5]])}
    e = np.asarray([[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 1]], bool)
    idx, v = fastest(x, e, 0, [True, True, True, False], "reader")
    assert idx.tolist() == [1, 2, -1]
    assert v[0] == 0.4 and v[1] == 1 / 3 and np.isnan(v[2])
    s = bands("v", v)
    assert s["valid_v"] == 1 and s["lo_v"] == 1 / 3 and s["hi_v"] == 1 / 3
    assert bands("v", v[[0, 2]])["lo_v"] is None
    assert e.all(axis=1).tolist() == [True, True, False]


def test_pairs_with_replacement_preserve_question_weight():
    x, s = reshape([*article(0, 20, 3), *article(1, 5, 0)])
    a = paired(x, [[0, 1], [1, 1], [1, 0]])
    assert a["correct"][:, 0].tolist() == [23, 8, 23]
    assert np.isnan(ratio(a["hard"], a["difficult"])[1]).all()
    rows = list(totals(x, s))
    assert rows[0]["accuracy"] == 23 / 25 and rows[-1]["hard_acc"] is None
    u = list(comparisons(x, draws=100))
    assert u == list(comparisons(x, draws=100))
    ns = [r for name, r in u if name == "challenge"]
    assert len(ns) == len(TRIALS) * 6 and not any(r["supported"] for r in ns)
    assert not any(r["lower_quality"] for r in ns if r["objective"] == "human")
    wins = [r for name, r in u if name == "winners"]
    assert sum(r["selected"] for r in wins) == len(ns) * 100


def test_amortization_intervals():
    x, s = reshape([*article(0, 11, 2)])
    for r in crossover(x):
        for t in (0, 1, 3, 4, 7, 10, 10000):
            where = r["region"]
            true = t * r["per_repeat"] >= r["prep_debt"]
            assert true == (
                where == "all"
                or (where == "above" and t >= r["repetitions"])
                or (where == "below" and t <= r["repetitions"])
            )


@pytest.mark.parametrize(
    "bad",
    [
        "n",
        "source",
        "lost",
        "same",
        "moved",
        "arithmetic",
        "writer",
        "layers",
        "storage",
        "total",
        "calls",
    ],
)
def test_damage_detected(bad):
    a = list(article(0, 20, 3))
    a[-1][bad] = "broken" if bad == "source" else a[-1][bad] + 100
    with pytest.raises(ValueError):
        reshape(a)


def test_duplicate_exclusion():
    a = list(article(0, 20, 3))
    with pytest.raises(ValueError):
        reshape([*a, a[-1]])
    with pytest.raises(ValueError):
        reshape(a[1:])
