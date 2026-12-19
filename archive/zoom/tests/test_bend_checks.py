import numpy as np
import pytest

from src.bend import DIM, STEPS, TRIALS, Source, arrays, coefficients
from src.bend_reader import (
    RASTERS,
    changes,
    labels,
    measure_raster,
    path_check,
    point_check,
    read,
    replay_probes,
)
from src.orient import normalize
from src.orient_compare import design, raw_scores


def test_independent_readers():
    rng = np.random.default_rng(349960)
    cs = [
        Source(normalize(rng.normal(size=(k, DIM))), rng.integers(1, 200, k), rng.uniform(-3, 3, k))
        for k in (3, 5, 58, 140)
    ]
    z = normalize(rng.normal(size=(11, DIM)))
    t = np.r_[0.0, 4.0, rng.uniform(0, 4, len(z) - 2)]
    truth = raw_scores(cs, t, z)
    curve = arrays(cs)
    old = {k: np.stack([design(c, k) for c in cs]) for k in ("adaptive", "unit8")}
    controls = {f"unit{k}": coefficients(cs, k) for k in TRIALS}
    data, calls = point_check(curve, old, controls, t, z, truth)
    for k, fun in calls.items():
        assert np.array_equal(read(k, fun()), data[k]["winner"])
    account, _, checks, mids, exact = path_check(curve, controls, cs, z, t, truth)
    ptr, leaf, count = account["curve"]
    assert len(leaf) == len(mids) and len(count) == len(z)
    assert exact.shape == (len(z), 65) and checks.shape == (len(z), 2)
    for m in RASTERS:
        lookup = account[f"lookup{m}"]
        direct = account[f"raster{m}"]
        for q, (i, j) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
            measured = measure_raster(lookup[q], direct[q], leaf[i:j])
            assert 0 <= measured["wrong"] <= STEPS and measured["unknown"] <= STEPS
            assert np.array_equal(labels(leaf[i:j], np.linspace(0, STEPS, m)), lookup[q])


def test_cells_and_ties():
    x = np.array(
        [[0, STEPS // 4, 1, 1, 0], [STEPS // 4, STEPS // 2, -1, 2, 0], [STEPS // 2, STEPS, 2, 1, 0]]
    )
    t = np.array([0, STEPS // 4, STEPS // 2, STEPS])
    assert changes(x[:, 2]) == 1
    assert np.array_equal(labels(x, t), [1, -1, 2, 2])
    assert replay_probes(x, t, np.array([1, 1, 2, 2])) == 4
    with pytest.raises(ValueError):
        replay_probes(x, t, np.array([1, 7, 2, 2]))
    mismatch = measure_raster(np.array([1, 2, 2]), np.array([2, 2, 2]), x)
    assert mismatch == dict(
        switches=0, different=1, compared=3, wrong=STEPS // 4, unknown=STEPS // 4
    )
