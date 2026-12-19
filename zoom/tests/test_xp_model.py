from types import SimpleNamespace

import numpy as np
import pytest

from experiments import xp_read
from src.xp_model import alternate, compare, flatten, groups, pad, positions, posterior, probes
from src.xp_tokens import Lines


def material():
    x, y, z = [], [0], []
    n = 67
    for i in np.random.default_rng(4135).integers(5, 1021, size=n):
        start = len(x)
        x.extend([0, 47, 2] + [15] * (i - 4) + [2])
        y.append(len(x))
        z.append([10, 14, start + 3, len(x) - 1])
    return Lines(np.array(x), np.array(y), np.arange(n), np.array(z), np.arange(n + 1)).verify()


def test_masked_source_sequence_edges_and_positions():
    x, m = pad([[0, 17, 2, 47, 2], [0, 56, 2, 67, 86, 2]], 6)
    assert positions(m).tolist() == [[2, 3, 4, 5, 6, 1], [2, 3, 4, 5, 6, 7]]
    y = alternate(x, m)
    assert np.array_equal(x[m], y[m]) and y[0, 5] != 1
    with pytest.raises(ValueError):
        pad([[0, 2, 1, 7, 2]])
    a = material()
    tests = dict(probes(dict(tiny=a)))
    assert {63, 64, 65, 512, 513} <= {v.shape[1] for v, _ in tests.values()}
    assert len(tests) == 8


def test_repeated_consistent_output_cannot_hide_a_difference():
    scores = np.array([[-900.0, 0.0], [900.0, 0.0], [0.0, 0.0], [90.0, 90.0]], "f")
    np.testing.assert_array_equal(posterior(scores), [1, 0, 0.5, 0.5])
    x = {"rank": np.array([0.5]), "token": scores}
    y = {"rank": np.array([0.501]), "token": scores - 0.01}
    assert compare("fp32", x, x, x, x)["pass_all"]
    with pytest.raises(ValueError):
        compare("fp32", x, y, x, x)
    z = {"rank": x["rank"], "token": scores.copy()}
    z["token"][2, 1] = -2.0
    r = compare("fp32", x, x, z, z)
    assert not r["pass_all"] and r["flips_1"] == 1 and r["masked_flips_1"] == 1
    assert r["flips_0"] == 0


def test_batching_does_not_duplicate_a_visible_position():
    a = material()
    batches = list(groups(a, max_tokens=900, max_area=180000, limit=7))
    ix = np.concatenate([k for k, _, _ in batches])
    assert np.array_equal(ix, np.argsort(a.length, kind="stable"))
    for j, x, m in batches:
        assert len(j) <= 7 and x.shape == m.shape
        assert np.array_equal(m.sum(axis=1), a.length[j])
        assert len(j) == 1 or (x.size <= 900 and x.size * x.shape[1] <= 180000)

    def net(x, m):
        return np.ones(len(x)), np.stack((x, m), axis=-1)

    out, price = xp_read.collect(net, batches)
    assert price["padded"] >= len(a.ids) and len(out["token"]) == len(a.ids)
    target = np.concatenate([a.entry(j)[0] for j in out["ix"]])
    assert np.array_equal(target, out["token"][:, 0])
    assert flatten(net(x, m), m)["token"].shape == (m.sum(), 2)


def test_second_pass_recalculates_while_verified_restarts_resume(tmp_path, monkeypatch):
    for k in ("READ-CODE", "MODEL-CODE", "CHOICE", "LAYOUT"):
        (tmp_path / f"XPROVENCE-{k}.sha256").write_text(k)
    monkeypatch.setattr(xp_read, "RUN", tmp_path)
    monkeypatch.setattr(xp_read, "ROOT", tmp_path)
    tracker = SimpleNamespace(count=0, offset=0)

    def net(x, m):
        tracker.count += 1
        return np.ones(len(x)), np.stack((x + tracker.offset, m), axis=-1)

    batches = list(groups(material()))[:2]
    xp_read.digest("fp32", "books_dev", 0, "export", batches, net)
    xp_read.digest("fp32", "books_dev", 0, "export", batches, net)
    assert tracker.count == 2
    tracker.offset = 2
    with pytest.raises(ValueError):
        xp_read.digest("fp32", "books_dev", 0, "verify", batches, net)
    tracker.offset = 0
    xp_read.digest("fp32", "books_dev", 0, "verify", batches, net)
    assert tracker.count == 6
    (tmp_path / "XPROVENCE-CHOICE.sha256").write_text("different")
    with pytest.raises(ValueError):
        xp_read.digest("fp32", "books_dev", 0, "verify", batches, net)
