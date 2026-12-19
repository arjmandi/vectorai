from pathlib import Path

import numpy as np
import pytest

from src.switch import CASES, KEYS, archive, key, movement, open_archive, order
from src.switch_grade import COMPONENTS, reports, reselect


def test_repeated_order_and_unique():
    assert len(set(CASES)) == 6
    assert order(1) == order(2)[::-1]
    with pytest.raises(ValueError):
        key("invented", 0)
    with pytest.raises(ValueError):
        order(0)


def test_sealed(tmp_path):
    a = dict(key=np.array([42]))
    h = archive("x", a, True, tmp_path)
    assert archive("x", a, False, tmp_path) == h
    assert open_archive("x", h, tmp_path)["key"][0] == 42
    with pytest.raises(ValueError):
        archive("x", a, True, tmp_path)
    with pytest.raises(ValueError):
        archive("x", dict(key=np.array([43])), False, tmp_path)
    with pytest.raises(ValueError):
        open_archive("x", "corrupt", tmp_path)


def test_changes_are_ordered_by_question():
    d = {k: np.arange(3) for k in KEYS}
    d.update(
        depth=np.array([1, 1, 1]),
        tags=np.zeros((3, 4)),
        endpoints=np.zeros((3, 2)),
        credit=np.array([[1, 0], [1, 0], [1, 0]]),
        raw=np.zeros((3, 2, 7)),
        score=np.zeros(3),
    )
    b = dict(
        d,
        depth=np.array([2, 0, 1]),
        credit=np.array([[1, 1], [0, 0], [1, 0]]),
        tags=d["tags"].copy(),
    )
    b["tags"][[1, 2], 2] = 1
    row = movement(d, b)
    assert row["depth_changes"] == 2 and row["calls_replaced"] == 1
    assert row["interval_changes"] == 2 and row["moved"] == row["same"] == 1
    with pytest.raises(ValueError):
        movement(d, dict(b, cost=np.array([1, 1, 1])))


def test_competitor_reselection():
    n = np.full((10001, 4), 100)
    s = np.full(n.shape, 77.0)
    d = np.full(n.shape, 73.0)
    h = np.full(n.shape, 72.0)
    h[1::2] = 80
    rows = reselect(s, h, d, n)
    assert rows[2]["against"] == "best"
    assert np.isclose(rows[2]["delta"], 4) and np.isclose(rows[2]["lo"], -3)
    assert rows[2]["direct_larger"] == rows[2]["step_larger"] == 5000


def test_original_live_envelope_when_all_methods_identical():
    path = Path(__file__).resolve().parents[1] / "results" / "cashew_draws.npz"
    with np.load(path) as a:
        x = dict(a)
    y = {k + "_" + key(m, s): x[f"{k}_1535_{s}"] for m, s in CASES for k in COMPONENTS}
    r = reports(x, y)
    assert len(r["scores"]) == 3 and len(r["effects"]) == 12
    assert all(t["delta"] == 0 for t in r["effects"])
    assert [t["joint"] for t in r["joint"]] == [45, 86] * 3
    with pytest.raises(ValueError):
        reports(x, dict(y, bill_step_s0=y["bill_step_s0"] - 1))
