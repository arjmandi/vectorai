import os
import shutil

import numpy as np
import pytest

from experiments.wave_native import Native, compile_engine, generate
from src.waves import dense


@pytest.fixture(scope="module")
def machine():
    if not shutil.which(os.environ.get("CXX", "c++")):
        pytest.skip("Optional C++ compiler is missing")
    return compile_engine()


@pytest.mark.parametrize("size", [8, 12, 100, 670, 70000])
def test_native_mixed_signals(size, machine):
    rng = np.random.default_rng(size)
    for count in (0, 1, 2, min(6, size), min(100, size)):
        z = generate(size, count, 5, rng, machine)
        for j in [1, 3, 8]:
            ref, scores, _, _ = z.run("dense", j)
            for name in ["radius", "adaptive", "fallback"]:
                i, v, _, _ = z.run(name, j)
                np.testing.assert_allclose(v, scores, atol=1.0e-9, rtol=1.0e-9)
                if size < 1000:
                    assert np.array_equal(ref, i)
            if size < 1000:
                x = np.zeros((size, 3))
                x[z.pos[:count]] = z.v[:count]
                row = dense(*x.T)
                np.testing.assert_allclose(row[ref[0]], scores[0], rtol=1.0e-10, atol=1.0e-12)


def test_native_zero_and_repeated_ties(machine):
    z = Native([100], [0, 4], [12, 17, 40, 55], [[0, 0, x] for x in [0, 1, 0, 1]], machine)
    for tag in ["dense", "radius", "adaptive", "fallback"]:
        ids, v, _, _ = z.run(tag, 8)
        assert ids[0].tolist() == [17, 55, 0, 1, 2, 3, 4, 5]
