from dataclasses import replace

import numpy as np
import pytest

from src.bearings import weights
from src.carriers_fit import ALL, TABLES, Family, Writer, choose, dictionary, probe_set, scalar
from src.compass import Packet, Reader, Shared, average, unit
from src.compass_fit import Stats, Target, full, top8


def example():
    rng = np.random.default_rng(39)
    base = Shared(
        unit(rng.normal(size=(27, 16))).astype("<f2"),
        np.eye(16, dtype="<f4"),
        np.eye(16, dtype="<f4"),
    )
    ptr = np.arange(0, 60, 5)
    ids = rng.integers(len(base.table), size=ptr[-1], dtype="u2")
    v = rng.normal(size=(len(ids), 16)).astype("<f2")
    dev = dict(
        ptr=np.array([0, 3, 10]),
        ids=rng.integers(27, size=10, dtype="u2"),
        v=rng.normal(size=(10, 16)).astype("<f2"),
    )
    probes = rng.normal(size=(24, 16)).astype("<f2")
    return base, v, ids, ptr, probes, dev


@pytest.mark.parametrize("name", TABLES)
def test_dictionary(name):
    old = example()[0]
    known = np.arange(len(old.table)) % 3
    x = old.table.astype(float)
    obs = x * known[:, None]
    new = dictionary(name, old, known, obs, -x, 0.5 * x)
    assert new.query is old.query and new.dual is old.dual
    if name == "isolated":
        np.testing.assert_array_equal(new.table, -old.table)
    elif name == "average":
        np.testing.assert_array_equal(
            new.table, ((obs + 4 * x) / (known[:, None] + 8)).astype("<f2")
        )
    elif name == "missing":
        np.testing.assert_array_equal(new.table[known > 0], old.table[known > 0])
        np.testing.assert_array_equal(new.table[known == 0], unit(x[known == 0]).astype("<f2"))
    else:
        np.testing.assert_allclose(new.table, old.table, atol=0.0005)
    with pytest.raises(ValueError):
        dictionary(name, old, known, obs[:-1], -x, x)


def test_sampling():
    _, v, ids, ptr, u, _ = example()
    data, rows = probe_set(u, v, ids, ptr)
    assert len(rows) == len(set(rows)) == 12
    np.testing.assert_array_equal(data[:24], unit(u))
    np.testing.assert_array_equal(data[24:], unit(v[rows]))
    np.testing.assert_array_equal(rows, probe_set(u, v, ids, ptr)[1])
    with pytest.raises(ValueError):
        probe_set(u[1:], v, ids, ptr)


@pytest.mark.parametrize("focus", [False, True])
def test_fit_minimizer(focus):
    rng = np.random.default_rng(39)
    forecast = rng.normal(size=(24, 30))
    y = rng.normal(size=(24, 30)) + forecast * np.linspace(-1, 3, 30)
    forecast[:, 5] = 0
    idx = top8(y)
    w = np.ones_like(y)
    if focus:
        w[np.arange(24)[:, None], idx] = 32
    actual = scalar(y, forecast, idx if focus else None)
    reference = np.clip(
        (np.mean(w * forecast * y, axis=0) + 1e-5)
        / (np.mean(w * forecast * forecast, axis=0) + 1e-5),
        0,
        2,
    )
    np.testing.assert_allclose(actual, reference, rtol=2e-15, atol=1e-15)
    assert actual[5] == 1
    with pytest.raises(ValueError):
        scalar(y[:-1], forecast, idx)
    with pytest.raises(ValueError):
        scalar(y, forecast, idx[:, :1])


def test_slope_and_adjustment():
    rng = np.random.default_rng(213)
    q = unit(rng.normal(size=(64, 16)))
    m, d = [Stats(rng.normal(size=(12, 16)), np.ones(12)) for _ in range(2)]
    y, forecast = [rng.normal(size=(64, 12)) for _ in range(2)]
    f = Family(q, y, d, m, forecast)
    model = ALL["prior-tilt-general-weighted-08"]
    a = f.solve(model, np.eye(16), q, 16)
    np.testing.assert_allclose(a.score(q, q @ m.center.T), q @ d.center.T, atol=1e-14)
    b = f.solve(replace(model, fit="adjust"), np.eye(16), q, 16)
    error = b.score(q, forecast) - y
    np.testing.assert_allclose(q.T @ error / len(q) + 0.05 * (b.coef - a.coef).T, 0, atol=1e-15)
    np.testing.assert_allclose(error.mean(axis=0) + 0.05 * b.bias, 0, atol=1e-15)


def test_all_recipes_and_selection():
    assert len(ALL) == 508
    scores = dict.fromkeys(ALL, 0.0)
    scores["carried-tilt-general-adjust-08"] = 1.0
    scores["prior-tilt-book-flat-16"] = 1.0
    sel = choose([scores, scores])
    assert sel["field"].name == "carried-tilt-general-adjust-08"
    assert sel["swap_panel"].panel == "book"
    assert sel["drop_dict"].name == "prior-tilt-general-adjust-08"
    assert sel["new"].name == "prior-tilt-book-flat-16"
    assert sel["prior_slope"].name == "prior-tilt-analytic-slope-08"
    assert len(sel) == 22
    with pytest.raises(ValueError):
        choose([scores])
    with pytest.raises(ValueError):
        choose([scores, {}])


@pytest.mark.parametrize("panels", [(), ("book",), ("general",), ("general", "book")])
def test_packed_matches_deployment_without_dev_questions(panels):
    base, v, ids, ptr, probes, dev = example()
    all_recipes = [
        r
        for r in ALL.values()
        if r.table == "prior" and r.bits == 4 or r.name == "prior-max-analytic-raw-16"
    ]
    trained = Writer(base, v, ids, ptr, probes, dev)
    records = {s: (row, blob) for s, row, blob in trained.candidates(base, all_recipes)}
    separate = Writer(base, v, ids, ptr, probes, panels=panels)
    selected = [s for s in all_recipes if s.panel in panels or s.panel == "analytic"]
    target = Target(average(full(v, ptr, dev["v"]), dev["ptr"], weights(ids, ptr, dev["ids"])))
    for spec, _, blob in separate.candidates(base, selected):
        info, earlier = records[spec]
        assert earlier == blob
        reader = Reader(base, Packet.read(blob, base))
        reading = reader.score(dev["v"], dev["ids"], dev["ptr"])
        measures = target.compare(reading).summary()
        assert measures["overlap"] == info["overlap"]
        assert measures["error"] == pytest.approx(info["error"], abs=1e-13)
        assert info["utility"] == info["overlap"] - 0.25 * info["error"]
