"""Bounds use a pseudometric on decoder outputs rather than a score on text windows."""

import itertools

import numpy as np
import pytest
from number_bound import certificate, distance


def test_all_singletons():
    mask = np.array([0, 0, 1, 1], bool)

    def d(x, y):
        return distance(np.array([x]), np.array([y]), mask)

    assert d(0, 1) == 0 and d(2, 3) == 1 and d(1, 2) == 1
    for t, r, u, v, uu, vv in itertools.product(range(4), repeat=6):
        g = d(r, u) - d(r, v)
        if g < 0:
            continue
        row = certificate(g, d(t, r), d(u, uu), d(v, vv), d(t, u) - d(t, v), d(t, uu) - d(t, vv))
        if d(t, r) == 0:
            assert row["initial"] == row["estimated"]
        if row["final_lo"] > 0:
            assert row["final"] > 0


def test_bad_proof():
    with pytest.raises(ValueError):
        certificate(4, 1, 1, 1, 1, 2)
    with pytest.raises(ValueError):
        certificate(4, 0, 0, 0, 4, 3)
    with pytest.raises(ValueError):
        certificate(-1, 1, 0, 0, 0, 0)
    with pytest.raises(ValueError):
        distance(np.ones(4, int), np.ones(3, int), np.ones(2, bool))
