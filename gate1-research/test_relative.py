"""Verify the analytic conditioning independently by enumerating every joint assignment."""

import itertools

import numpy as np
import pytest
import torch
from relative_law import condition, evidence
from relative_wire import DESIGNS, read, tag, write
from test_pool import break_bytes
from test_relation import inputs
from turn_planes import GRID, butterfly
from turn_wire import values


@pytest.mark.parametrize("width", [1, 4])
def test_exact_posterior(width):
    rng = np.random.default_rng(width)
    p = rng.dirichlet(np.ones(3), size=7)
    p[3, 1] = 0
    p[3] /= p[3].sum()
    loc = np.array([[3, 2, 6, 0]])[:, :width]
    a = rng.normal(size=(1, width, 3)) * 6
    logs = evidence(torch.from_numpy(a))
    actual, orientation = condition(torch.from_numpy(p), torch.from_numpy(loc), logs)
    expected = np.zeros((width, 3))
    total = np.zeros(len(logs))
    for combo in itertools.product(range(3), repeat=width):
        score = a[0, np.arange(width), combo]
        mass = p[loc[0], combo].prod()
        for h in range(len(logs)):
            joint = mass / np.prod(1 + np.exp((2 * h - 1) * score))
            total[h] += joint
            expected[np.arange(width), combo] += joint
    truth = p.copy()
    truth[loc[0]] = expected / total.sum()
    np.testing.assert_allclose(actual.numpy(), truth, rtol=1.0e-12)
    np.testing.assert_allclose(orientation[:, 0].numpy(), total / total.sum(), rtol=1.0e-12)


@pytest.mark.parametrize("kind", DESIGNS)
@pytest.mark.parametrize("divisor", [2, 128])
def test_terminal_costs_and_signs(kind, divisor):
    p, g, x = inputs(153)
    cap = 448
    cfg = dict(level=1, gain=12, slope=24.0, profile="active", shift=384, budget=96, kind=kind)
    w, r = write(p, g, x, cap, divisor=divisor, **cfg)
    assert r["prefix"] + 96 == 8 * (cap - r["header"] - r["regions"] - r["padding"]) - r["rounding"]
    data = read(tag(w, "field", True), p)
    assert data["divisor"] == divisor
    assert data["soft"] and data["method"] == "field"
    np.testing.assert_array_equal(data["g"], g)
    loc = data["sites"]
    assert np.unique(loc).size == loc.size == r["sites"]
    axis = data["axis"]
    assert (data["signs"][loc, axis] == 0).all()
    z = butterfly(x, 1)[:, 0] / np.sqrt(2.0)
    sign = np.where(z[loc, axis] * GRID >= data["threshold"], 1, -1)
    if kind != "individual":
        sign *= sign[:, :1].copy()
    center = values(p, g, 1, 12)["expected"][loc, :, axis]
    delta = center - data["threshold"][:, :, None] / GRID
    np.testing.assert_allclose(data["scores"], 24 * sign[:, :, None] * delta)
    for wrong in break_bytes(w):
        with pytest.raises(ValueError):
            read(wrong, p)
