"""Cross-context wire and experiment regressions."""

import numpy as np
import pytest
import torch
import window_static as ws
import window_wire as ww
from test_research import corrupt
from window_data import anchor, key
from window_model import SPAN, run
from window_report import diff
from window_score import contrast, masks, nested
from window_train import ORDER, params, predict

from interpreter import PEOPLE
from stories import Question


def test_anchor():
    rng = np.random.default_rng(77)
    for task, doc in [
        (2, ["John got the apple there.", "John travelled to the office."]),
        (2, ["John moved to the kitchen.", "John took the milk there."]),
        (5, ["Bill got the milk there.", "Bill passed the milk to Fred."]),
        (9, ["Mary is no longer in the kitchen."]),
        (9, ["Mary travelled to the office."]),
    ]:
        alt, a, b = anchor(task, doc, rng)
        assert a.question == b.question and a.prefix == b.prefix and a.answer != b.answer
        assert a.support == b.support and len(doc) == len(alt)
        assert key(doc) != key(alt)
    assert key(["John moved to the kitchen."], True) == key(["Daniel went to the bathroom."], True)


def test_caps_and_encoding():
    for length in (0, 1, 16, 19, 32, 260, 799):
        rooms = np.arange(length) % 6
        w = ww.write_rooms(rooms)
        np.testing.assert_array_equal(ww.read_rooms(w, length), rooms)
    for n in range(500):
        count = ww.fit_count(n, 10000)
        assert ww.binary_width(count) <= n < ww.binary_width(count + 1)
    with pytest.raises(ValueError):
        ww.read_rooms(b"\xff", 1)
    with pytest.raises(ValueError):
        ww.write_rooms([7])


def mini():
    a, b, c = ww.PEERS[:3]
    fields = np.array(
        [
            [0, PEOPLE.index("Sandra"), 1, -1, -1],
            [2, PEOPLE.index("Sandra"), -1, 1, -1],
            [2, a, -1, 0, -1],
            [4, b, -1, 0, c],
            [1, PEOPLE.index("Mary"), 4, -1, -1],
        ]
    )
    off = [0, 2, 4, 5]
    p = dict(center=np.zeros(1536, "f4"))
    rng = np.random.default_rng(177)
    for t, rows in zip(ww.TASKS, ww.sites_by_task(fields, off), strict=True):
        coarse = ww.simplify(rows)
        f = np.unique(np.vstack([rows, coarse[coarse[:, 0] < 2]]), axis=0)
        p[f"facts{t}"] = f
        p[f"means{t}"] = rng.normal(size=(len(f), 1536)).astype("f4")
        p[f"cells{t}"] = np.unique(coarse, axis=0)
        p[f"coef{t}"] = np.zeros((5, 24), int)
    return fields, off, p


def test_event_packet_priorities():
    f, off, p = mini()
    target = ww.estimates(f, off, p)
    for profile in ww.PROFILES:
        w, cost = ww.fit(target, f, off, p, 2048, profile)
        assert len(w) == 2048 and cost["patch"] == 3
        assert (
            sum(cost["events"])
            + sum(cost[k] for k in ("header", "locations", "residual", "patch", "padding"))
            == 2048
        )
        for mode in ww.METHODS:
            v = ww.relabel(w, mode)
            assert v[32:] == w[32:]
            z, o, c, m, pro = ww.initial(v, p)
            assert m == mode and pro == profile
            np.testing.assert_array_equal(z, target)
            np.testing.assert_array_equal(o, off)
            assert (c == 1).all()
        for bad in corrupt(w):
            with pytest.raises(ValueError):
                ww.initial(bad, p)
    w, meta = ww.fit(target, f, off, p, 33, "priority")
    assert meta["empty"] and meta["overflow"] > 0
    assert not np.any(ww.initial(w, p)[0])


@pytest.mark.parametrize("m", ORDER)
def test_field_shared_architecture(m):
    args = params(m, 9, 7)
    weights = {k: v.detach().numpy().astype(float) for k, v in args.items()}
    features = np.random.default_rng(612).normal(size=(3 * SPAN, 9)).astype("f8")
    obs = run(features, weights, m)
    direct = predict(
        torch.from_numpy(features.reshape(3, SPAN, -1)), {k: v.double() for k, v in args.items()}, m
    )
    np.testing.assert_allclose(obs, direct.detach().numpy().reshape(obs.shape), atol=1.0e-10)
    ablated = run(features[:22], weights, m)
    np.testing.assert_allclose(obs[:12], ablated[:12], atol=1.0e-10)
    if m == "ode":
        t = features.copy()
        t[0] *= -1
        act = run(t, weights, m) - obs
        assert np.linalg.norm(act[1:12]) > 1.0e-6
        assert np.linalg.norm(act[12:]) == 0


@pytest.mark.parametrize("m", ws.MODES)
def test_static_wires(m):
    rng = np.random.default_rng(718)
    frame = dict(center=np.zeros(128, dtype="f4"), basis=np.eye(128, dtype="f4"))
    p = dict(
        pca=np.eye(128, ws.MAX_B, dtype="f4"), means=np.broadcast_to([-1.0, 1.0], (ws.MAX_B, 2))
    )
    p["c6"] = rng.normal(size=(64, 128)).astype("f4")
    x = rng.normal(size=(100, 128)).astype("f4")
    w, meta = ws.encode(x, frame, p, m, 2048)
    assert len(w) == 2048 == meta["header"] + meta["body"] + meta["padding"]
    assert ws.solve(w, frame, p).shape == x.shape
    for bad in corrupt(w):
        with pytest.raises(ValueError):
            ws.read(bad)


def test_grade():
    a = np.ones((250, 1), int)
    b = a.copy()
    b[80] = 2
    q = Question("Is John in the kitchen?", 250, "yes", (228,), 0)
    assert nested(a, b, [q], [True]) == [[0, 1, 1], [0, 1, 1], [0, 0, 0]]
    b[80] = 1
    assert nested(a, b, [q], [False]) == [[0, 1, 0], [0, 1, 0], [0, 1, 0]]
    words = ["x"] * 250
    changed = words.copy()
    changed[45] = "y"
    mask = masks(words, changed)
    assert [int(r.sum()) for r in mask.values()] == [1, 11, 238]
    edits = np.ones((3, 3), bool)
    stats = contrast(2 * a, a, a, a, edits, edits, mask)
    assert stats["neighbor"]["energy"] == stats["neighbor"]["sse"] == 11
    p = np.arange(10001) % 2
    values = {"ode": np.full(len(p), 1.2), "x": p, "y": 1 - p}
    assert diff(values, ["x", "y"], 1)["lo"] == pytest.approx(0.2)
