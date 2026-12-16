from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog

from src.allowance import SCALE
from src.beacon import locate, profile
from src.iris import PLANS, STATIC, allocation, orders
from src.iris_grade import FULL, LABELS, NAMES, UNIT, mixtures, records, study, validate
from src.opportunity import fees
from src.rank_forecast import opening


def toy(n=208):
    rng = np.random.default_rng(515)
    length = rng.integers(61, 367, (n, 8))
    y = dict(
        lengths=length,
        question=rng.integers(8, 19, n),
        prior=-np.sort(rng.uniform(-7.0, 7.0, (n, 8)), axis=1),
        head=rng.uniform(-2, 3, (n, 8, 6)),
    )
    y["head"][:, :, :2] = [4, 7]
    cost = fees(length, y["question"])
    rank = orders(y, rng.uniform(0.0, 1.0, (n, 8)))
    choices = []
    c = cost[np.arange(n), rank[2, :, 0]]
    for _, cap in PLANS:
        k, _ = allocation(rng.uniform(0.0, 1.0, (n, 3)), c, cap)
        choices.append(k)
    actions = np.stack(choices)
    replies = rng.normal(size=(*cost.shape, 7))
    replies[..., 0:2] = [7, 19]
    replies[..., 6] = cost
    grade = rng.uniform(0.0, 1.0, (n, 8, 5, 2)).astype("f")
    source = rng.integers(0, 8, n)
    truth = dict(
        cluster=np.arange(n) % 5, source=(np.arange(8) == source[:, None]).astype(int), grade=grade
    )
    return y, rank, actions, replies, truth


@pytest.mark.parametrize("seed", range(7))
def test_spatial_optimum(seed):
    rng = np.random.default_rng(seed)
    n = 6
    c = np.sort(rng.integers(67, 167, (n, 4)), axis=1)
    c[0, 1:] = c[0, 1]
    y = rng.uniform(0, 1, (n, 3))
    v = np.rint(SCALE * np.column_stack((y, np.zeros(n)))).astype(int)
    i = np.arange(n)
    for cap in [108, 114, 135, 180]:
        if c[:, 0].sum() > n * cap:
            with pytest.raises(ValueError):
                allocation(y, c, cap)
            continue
        w, receipt = allocation(y, c, cap, True)
        best = min(v[i, z].sum() for z in product(range(4), repeat=n) if c[i, z].sum() <= cap * n)
        assert v[i, w].sum() == best
        assert c[i, w].sum() == receipt["billed"] <= cap * n
        assert w[0] in [0, 3]
        assert receipt["checked"] == 1


def test_free_action_and_tied_work():
    y = np.array([[1, 2, 1, 6], [2, 1, 0, 9], [7, 0, 8, 11], [6, 7, 5, 4]])
    b = np.tile([0, 5, 5, 10], (len(y), 1))
    cap = np.tile([0, 3, 5, 6, 9, 10, 15], (len(y), 1))
    values, first, _ = mixtures(b, y, cap, ("zero", "one", "two", "three"))
    assert first[0].cost == 1
    for i, j in np.ndindex(values.shape):
        ref = linprog(-y[i], b[i : i + 1], [cap[i, j]], [np.ones(4)], [1])
        assert ref.success and abs(ref.fun + values[i, j]) < 1e-8


def test_unchanged_rank_and_cost_contracts():
    y, rank, actions, replies, truth = toy()
    t = records(y, rank, actions, replies, truth)
    summary, frontier, pairs = study("a", t, 50)
    assert len(summary) == 252 and len(frontier) == 6 and len(pairs) == 36
    gold = truth["source"]
    n = len(gold)
    i = np.arange(n)
    late, hard = profile(y, gold)
    assert np.array_equal(rank[1], opening(y))
    expected = y["prior"] + 1.5 * (replies[:, :, 3, 2] - 0.5 * replies[:, :, 3, 3])
    chosen = expected.argmax(1)
    original = truth["grade"][i, chosen, 4, 1].astype(float)
    ref = summary[NAMES.index(FULL)]
    assert np.isclose(ref["f1"], original.mean())
    assert np.isclose(ref["hard_f1"], original[hard].mean())
    assert np.isclose(ref["late_f1"], original[late].mean())
    assert np.isclose(ref["source"], gold[i, chosen].mean())
    assert np.isclose(summary[0]["f1"], np.mean(truth["grade"][i, locate(y), 0, 1]))
    for k, row in enumerate(actions):
        leader = rank[2, :, 0]
        out = t[k + len(STATIC)]
        assert out[LABELS.index("bill")].sum() == replies[i, leader, row, 6].sum()
        assert out[LABELS.index("f1")].sum() == np.sum(
            truth["grade"][i, leader, row + 1, 1] * float(UNIT), dtype=float
        )
    corrupted = t.copy()
    corrupted[-1, LABELS.index("reads"), 1] = 0
    with pytest.raises(ValueError):
        validate(corrupted)
    with pytest.raises(ValueError):
        records(y, rank[::-1], actions, replies, truth)
    with pytest.raises(ValueError):
        records(y, rank, np.full_like(actions, 3), replies, truth)
    # Changing a response outside the only bought location cannot alter any adaptive answer.
    r = replies.copy()
    outer = (rank[2, :, 0] + 1) % 8
    r[i, outer, :, 2] += 1.0e6
    updated = records(y, rank, actions, r, truth)
    assert np.array_equal(t[len(STATIC) :], updated[len(STATIC) :])
    assert not np.array_equal(t[: len(STATIC)], updated[: len(STATIC)])
