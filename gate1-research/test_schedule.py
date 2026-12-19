"""Checks for the reversed schedule and its direct controls."""

import math

import numpy as np
import pytest
import torch
from relation_law import DEPTH
from schedule_law import Schedule, phase, strength
from test_reach import fixture


def model(moving=False):
    a = fixture()
    # Independent random frozen weights, the same simplex geometry in both computations.
    a.__class__ = Schedule
    a.smallest = 1.0
    a.sum_error = 0.0
    a.guide = a.states(a.local).unsqueeze(0)
    a.moving_query = moving
    return a


def test_endpoint_measure():
    assert phase(0) == 0 and phase(DEPTH) == 1
    grid, weights = np.polynomial.legendre.leggauss(50)
    grid = DEPTH * (grid + 1) / 2
    for degree in range(7):
        total = (
            sum(math.exp(t) * phase(t) ** degree * k for t, k in zip(grid, weights, strict=True))
            * DEPTH
            / 2
        )
        assert abs(total / math.expm1(DEPTH) - 1 / (degree + 1)) < 2e-14


def test_reversal_null():
    a = model()
    with torch.inference_mode():
        b, c = [a.frozen(v, 24) for v in ("fall", "rise")]
        assert a.calls == 2
        torch.testing.assert_close(b, c, atol=2e-14, rtol=0.0)
        # Discrete response is exact for a single frozen constant target.
        y = a.transfer(a.local, "full", 0.5)
        for k in (1, 4, 16):
            for clock in ("phase", "time"):
                fixed = a.transfer
                a.transfer = lambda *args: y
                z = a.cascade("full", k, clock)
                a.transfer = fixed
                torch.testing.assert_close(z, a.mix(y), atol=2e-14, rtol=0.0)


def test_no_direct_local_dependence():
    a = model()
    q = a.local
    varied = q.clone()
    varied[0] = a.valid[0] / a.valid[0].sum().double()
    p = a.transfer(q, "rise", 0.8)
    y = a.transfer(varied, "rise", 0.8)
    torch.testing.assert_close(p[0], y[0], atol=1.0e-13, rtol=0.0)
    assert (p[1:] - y[1:]).abs().max() > 1.0e-6


def test_constant_moving_query_recovers_reference():
    a = model(True)
    with torch.inference_mode():
        torch.testing.assert_close(a.evolve("full", 4), a.integrate(), atol=3e-14, rtol=0.0)
    with pytest.raises(ValueError):
        strength("unknown", 0.0)
    with pytest.raises(ValueError):
        a.cascade("rise", 0)
