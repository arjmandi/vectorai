from itertools import product

import numpy as np
import pytest

from experiments.scope_pair_grade import audit
from src.scope_pair_compact import statistics
from src.scope_pair_grade import (
    AXES,
    DECISIONS,
    METHODS,
    READERS,
    active,
    bounds,
    by_passage,
    choices,
    details,
    directions,
    enrich,
    group_ids,
    interval_counts,
    intervals,
    validate,
    weights,
)
from src.scope_pair_teacher import Layout, Output


def test_rank_events_and_ties():
    x = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]],
        ]
    )
    y = np.array([[0, 1], [0, 1], [0, 1]])
    d, near, e = directions(x, y, np.ones(3, bool), True)
    assert d.tolist() == [1, 1, 0] and near.tolist() == [False, False, True]
    # [0,1) and [1,2) are both feasible but never at the same offset.
    assert bounds(interval_counts(e, 3)).tolist() == [1, 0, 0]
    x[1, 2, 1] = 1.0e-16
    x[:, 2, 0] = 1.0e6
    d, near, e = directions(x, y, np.ones(3, bool), True)
    assert d.tolist() == [1, 1, 1] and near[-1]


def test_constant_bias_limit_is_exact_on_two_labels():
    rng = np.random.default_rng(108)
    for n in [2, 3, 7]:
        for _ in range(10):
            x = rng.integers(-2, 3, size=(2, n, 3)).astype(float)
            z = rng.integers(0, 2, size=n)
            y = np.stack([z, 1 - z], axis=1)
            _, _, events = directions(x, y, np.ones(n, bool), True)
            cap = bounds(interval_counts(events, n))

            def success(delta, x=x, y=y):
                pred = np.argmax(x[:, :, :2] + [delta, 0], axis=2)
                return (pred == y.T).all(0).sum()

            assert cap[0] == max(success(d) for d in np.arange(-4, 5, 0.5))
            assert cap[1:].sum() == 0


def test_bound_on_three_labels():
    y = np.array(list(product(range(3), repeat=2)))
    y = y[y[:, 0] != y[:, 1]]
    rng = np.random.default_rng(211)
    for _ in range(15):
        x = rng.integers(-2, 3, size=(2, len(y), 3)).astype(float)
        _, _, events = directions(x, y, np.ones(len(y), bool), True)
        total = bounds(interval_counts(events, len(y))).sum()
        for u, v in product(range(-4, 5), repeat=2):
            assert (np.argmax(x + [u, v, 0], axis=2) == y.T).all(0).sum() <= total


def test_parts():
    y = np.array([[0, 1], [2, 1], [2, 2], [-1, -1], [-1, 0], [1, 1]])
    g = group_ids(y, np.array([True, True, False, True, True, False]))
    assert g.tolist() == [0, 1, 3, 2, 2, 3]
    assert active(g, "required").sum() == 4
    with pytest.raises(ValueError):
        group_ids(y, np.array([True] * len(y)))


def setup_panel(n=6):
    rng = np.random.default_rng(52090)
    owner = np.repeat(np.arange(n), 4)
    y = np.tile([[0, 1], [2, 1], [-1, 0], [0, 0]], (n, 1))
    g = group_ids(y, y[:, 0] != y[:, 1])
    q = len(y)
    f = rng.normal(size=(len(METHODS), 2, 2, q, 4))
    f[-1] = 0.0
    f[3, 1] = 0.0
    f[4] = f[0]
    r = f.copy()
    r[1, 0, 0, 0] = [0.0, 100.0, 101.0, 102.0]
    counts, events = choices(f, r, y, g)
    audit(f, y, g, counts)
    lay = Layout.queries(np.arange(4 * q + 1))

    def create():
        return Output(rng.normal(size=(2, 2, q, 3)), rng.normal(size=(2, 2, 4 * q)))

    ref = create()
    iso = create()
    out = [ref, iso] + [create() for _ in range(len(READERS) - 2)]
    out[4] = ref
    scores = np.array([statistics(lay, ref, iso, t, t) for t in out])
    sums = enrich(scores)
    assert sums.shape[3] == len(AXES)
    panel = by_passage(owner, g, dict(counts=counts, sums=sums))
    return dict(panel, events=events)


def test_rollup_and_family():
    p = setup_panel()
    rows = details(p)
    assert [r["n"] for r in rows["groups"]] == [24, 18, 6, 6, 6, 6]
    for r in rows["answers"]:
        if r["method"] == METHODS[-1] and r["subset"] == "required":
            assert r["assignment"] == 6 and r["both"] == 0 and r["ties"] == 12
    assert {r["change_error_pct"] for r in rows["energy"] if r["method"] == "exact"} == {0.0}
    results = intervals(p, draws=70)
    assert sum(x["primary"] for x in results["effects"]) == 6
    assert all(r["lo"] <= r["hi"] for r in results["intervals"])
    for row in results["effects"]:
        if row["primary"]:
            assert row["family_lo"] <= row["lo"] <= row["hi"] <= row["family_hi"]
    p["counts"][0, 0, DECISIONS.index("wins"), 0] += 30
    with pytest.raises(ValueError):
        validate(p)


def test_joint_draws_reused():
    a = weights(50, 101)
    b = weights(50, 101)
    assert np.array_equal(a, b) and (a.sum(1) == 50).all() and (a[0] == 1).all()
