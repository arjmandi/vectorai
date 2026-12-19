from itertools import product

import numpy as np
import phase_static as period
import pytest
from machine.attributes import WIDTHS
from phase_data import frames, validate
from phase_fit import encode, methods


def test_dp():
    rng = np.random.default_rng(59)
    columns = rng.integers(0, 4, (3, 12))
    for k in (3, 7, 9, 16, 24, 36):
        options, err = period.allocate(columns, k)
        brute = min(
            sum(c for c, _ in q)
            for q in product(*(list(period.candidates(c)) for c in columns))
            if sum(len(w) for _, w in q) <= k
        )
        assert err == brute
        assert err == sum(
            np.sum(np.tile(a, 12 // len(a)) != b) for a, b in zip(options, columns, strict=True)
        )


def test_packed_obs():
    rng = np.random.default_rng(495)
    x = np.stack([rng.integers(-1, d, 540) for d in WIDTHS], axis=1)
    for cap in (512, 2048):
        wire, error = period.encode(x, cap)
        assert len(wire) == cap and np.sum(period.read(wire) != x) == error
        for offset in (0, -1, 50):
            damaged = bytearray(wire)
            damaged[offset] ^= 1
            with pytest.raises(ValueError):
                period.read(damaged)


def test_fixture():
    validate(list(frames(12019)))


def test_pricing():
    rng = np.random.default_rng(452)
    n = 540
    x = np.stack([rng.integers(-1, d, n) for d in WIDTHS], axis=1)
    y = rng.normal(size=(n, 24))
    idx = dict(zoom=rng.permutation(n), state=rng.permutation(n))
    for method in methods(2048):
        if not method.startswith("tree"):
            wire, info = encode(y, method, 2048, idx, x)
            assert len(wire) == 2048 and info["used"] <= len(wire)
