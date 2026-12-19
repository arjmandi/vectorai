"""Independent check of the weight as a function of value uncertainty."""

from math import exp

import numpy as np
import pytest

from src.chestnut import Risk, Sites, sums


def fixed(p, sites):
    # Scan all attainable masses instead of accepting only the analytic maximizers.
    x = np.asarray(sites.menu)
    l0, a, b, d, z0, _, _, _ = p.constants
    z = z0 + d * x
    val = p.e * (1 - l0 / z)
    lo, hi = p.bracket
    for _ in range(52):
        w = (lo + hi) * 0.5
        g = (x * (b / z - w) + val).max()
        h = ((1 - x) * (w - a / z) + val).max()
        if g < h:
            hi = w
        else:
            lo = w
    return (lo + hi) * 0.5


@pytest.mark.parametrize("seed", range(80))
def test_direction(seed):
    rng = np.random.default_rng(seed % 20)
    u = rng.uniform(0.05, 0.95)
    c, e = rng.uniform(-1, 1), rng.uniform(0.1, 2)
    a, b = exp(c - e), exp(c + e)
    n = seed // 20
    counts = rng.integers(1, 10, n).tolist()
    sites = Sites(sums(counts)) if n else None
    t = 1 + (u * b / (1 - u)) * (1 - min(counts) / sum(counts) if n else 1)
    last = 0.0
    for rate in (0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999, 1.001, 2):
        r = Risk(u, a, b, t * rate)
        lo, hi = r.bracket
        w = fixed(r, sites) if sites else r.finite()
        assert w >= last - 1e-12
        if n == 1:
            assert abs(min(hi, (lo + hi + r.e * (hi - lo)) / 2) - w) < 1e-12
        if rate > 1:
            assert abs(w - hi) < 1e-12
        else:
            assert w < hi - 1e-13
        if sites:
            assert all(
                sites.risk(r, v) + 1e-12 >= sites.risk(r, w) for v in np.linspace(lo, hi, 13)
            )
        last = w
    if not n:
        step = 1e-6
        m = Risk(u, a, b, t * 0.47)
        w = m.finite()
        (_, x), (_, y), _ = m.options(w)
        derivative = (m.share(b * x + a * (1 - x)) - m.share(b * y + a * (1 - y))) / (1 + x - y)
        measured = (Risk(u, a, b, m.e + step).bisect() - Risk(u, a, b, m.e - step).bisect()) / (
            2 * step
        )
        assert abs(derivative - measured) < 2e-6
