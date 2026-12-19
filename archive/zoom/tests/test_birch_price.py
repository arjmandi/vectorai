import numpy as np
import pytest

from experiments.birch_report import cost_floor, pricing
from src.birch import BASE, SHAPES
from src.birch_price import increments, prior_work
from src.sparse_frontier import Hull


def test_all_histories():
    rng = np.random.default_rng(193877)
    a = rng.integers(10, 513, (60, 30, 32))
    keys = []
    gold = []
    values = []

    def add(key, x):
        keys.append(key)
        gold.append(SHAPES[BASE].work(x).sum(2))
        values.append(x.sum(2))

    add(("dense", "zero"), a[:, :, :0])
    for m in range(32):
        add(("dense", f"prior{m + 1}"), a[:, :, : m + 1])
        add(("dense", f"original{m + 1}"), a[:, :, 31 - m :])
    for m in range(33):
        add(("abc", f"fixed{m}"), a[:, :, :m])
    order = rng.permutation(len(keys))
    raw = np.stack(values, axis=2)[:, :, order]
    out = prior_work([keys[i] for i in order], raw)
    assert np.array_equal(out, np.stack(gold, axis=2)[:, :, order])
    assert out.max() > 2**31


@pytest.mark.parametrize("where,value", [(0, 1), (3, -5), (3, 21), (32, 1200)])
def test_bad_work(where, value):
    a = 20 * np.arange(33)[None, None, :].astype("i4")
    a[0, 0, where] = value
    with pytest.raises(ValueError):
        increments(a)


def test_support():
    u = 10987654321000
    work = np.array([[0, u, 2 * u]] * 4)
    h = np.array([[2450, 2670, 2700], [2500, 2550, 2650], [2580, 2682, 2760], [2600, 2601, 2602]])
    goal = np.full(len(h), 2682)
    p, m, w = cost_floor(Hull(work, h), work, h, goal)
    assert w.tolist() == [2, -1, 1, -1]
    assert p[0] == 2 * u and p[2] == u and np.isinf(p[[1, 3]]).all()
    assert np.isclose(m.value[0], 1.4 * u) and m.value[2] == u
    assert np.isnan(m.value[[1, 3]]).all()


def test_expanded_panel():
    names = [("teacher", s) for s in ("fixed0", "fixed1", "fixed2", "next_1_8_6")]
    top = names[-1]
    u = 10000000000
    cost = np.tile([0, 5 * u, 17 * u, 4 * u], (16, 1))
    v = np.tile([2382, 2632, 2752, 2736], (16, 1))
    row = [dict(mode=a, method=b) for a, b in names]
    data, ends, hist = pricing(
        "current", names, names[:-1], cost, v, np.full(16, 2736), row, {top}, top
    )
    (r,) = data
    assert r["reliable"] == r["robust"] == 1 and r["mix_ratio"] == 2.5
    assert r["higher"] == 2698
    assert np.isclose(ends[0]["share"], 5 / 12) and hist[-1]["chosen"]
    v[3, 2] = 2679
    data, _, _ = pricing("current", names, names[:-1], cost, v, np.full(16, 2736), row, {top}, top)
    assert data[0]["reliable"] == 0 and data[0]["mix_ratio_n"] == 14
