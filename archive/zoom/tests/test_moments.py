import os
from itertools import product
from shutil import which

import numpy as np
import pytest

from src.moments import bound, decision, rule, separated
from src.support import contributions, direct, distribution


def draw(seed):
    rng = np.random.default_rng(seed)
    n = 6 + seed % 9
    p = rng.uniform(0.002, 0.998, n)
    s = np.arange(n)
    return distribution(
        n, [0.6, 0.4], [((s[:3], p[:3]), (s[3:], p[3:])), ((s[:2], p[1:3]), (s[-4:], p[-4:]))]
    )


@pytest.mark.parametrize("seed", range(14))
def test_measurement_envelope(seed):
    law = draw(seed)
    d = law.degree
    k = min(law.count, 8)
    target = direct(law, k)
    np.testing.assert_allclose(rule(d, k).apply(law), target, atol=1.0e-12)
    path, stop = decision(target)
    for n in range(1, 6):
        w = rule(d, k, n)
        low, high = w.bounds(w.apply(law))
        assert np.all(low <= target + 1.0e-12)
        assert np.all(target <= high + 1.0e-12)
        cert = separated(low, high)
        if cert:
            np.testing.assert_array_equal(cert[0], path)
            assert cert[1] == stop


def test_check_all_supported_masses():
    # A point mass in a single count tests each extremal ray of the positive cone.
    x = np.array([0.25, 0.78, 0.997])
    w = np.array([0.05, 0.2, 0.04])
    tab = bound(100, 8, x, w)
    for m in range(2, 101):
        target = 2.0 / (m + np.arange(1, 9))
        lo, hi = tab.bounds(x**m @ tab.mat)
        assert np.all(lo <= target + 1.0e-14)
        assert np.all(hi >= target - 1.0e-14)
    with pytest.raises(ValueError):
        bound(1, 8, x, w)
    with pytest.raises(ValueError):
        bound(7, 8, x, -w)


def test_separated_rejects_stop_tie_and_inconsistent_prefixes():
    for v in [
        np.array([[0.4, 0.3], [0.2, 0.1]]),
        np.array([[0.5, 0.1], [0.3, 0.3], [0.1, 0.2]]),
        np.array([[0.4], [0.4]]),
    ]:
        assert separated(v, v) is None
    low = np.array([[0.6, 0.38], [0.3, 0.17], [0.09, 0.1]])
    high = low + 0.01
    order, stop = separated(low, high)
    for ex in product((False, True), repeat=6):
        path, choice = decision(np.where(np.array(ex).reshape(3, 2), low, high))
        assert np.array_equal(path, order) and choice == stop


@pytest.mark.skipif(not which(os.environ.get("CXX", "c++")), reason="Needs C++ compiler")
def test_batch_with_fallback_and_mixed_sizes():
    from experiments.kernel_native import Batch

    records = [draw(s) for s in range(60)]
    records.extend(
        [
            distribution(2, [1.0], [(([0], [0.5]), ([1], [0.99]))]),
            distribution(
                8, [1.0], [((np.arange(4), np.full(4, 0.25)), (np.arange(4, 8), np.full(4, 0.25)))]
            ),
        ]
    )
    batch = Batch(records, 3)
    for name in ["adaptive", "legendre", "jacobi", "coefficients"]:
        out = batch.run(name)
        assert out[-1, 11]
        for r, v in zip(records, out, strict=True):
            path, stop = decision(contributions(r))
            np.testing.assert_array_equal(v[: len(path)], path)
            assert v[8] == stop
