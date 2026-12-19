from itertools import product

import numpy as np
import pytest

from src.revision_area import HIGH, LOW, MID, Menu, gap, integrate


def menu(p, e):
    return Menu(
        tuple(str(i) for i in range(len(p))),
        tuple((i, i + 1) for i in range(len(p))),
        np.array(p, float),
        float(e),
    )


def brute_actions(m):
    include = np.array(list(product([0, 1], repeat=len(m.p))), int)
    totals = include @ m.p
    totals[0] = m.e
    return totals, np.maximum(1, include.sum(1))


def full_area(m):
    hits, weight = brute_actions(m)
    breakpoints = {LOW, HIGH}
    for i, wi in enumerate(weight):
        for j in range(i):
            if wi == weight[j]:
                continue
            u = (hits[i] - hits[j]) / (wi - weight[j])
            if LOW < u < HIGH:
                breakpoints.add(float(u))
    z = sorted(breakpoints)
    val = qty = fee = 0
    for a, b in zip(z[:-1], z[1:], strict=True):
        t = (a + b) / 2
        y = hits - t * weight
        best = int(y.argmax())
        val += y[best] * (b - a)
        qty += weight[best] * (b - a)
        fee += weight[best] * t * (b - a)
    return np.array([val, qty, fee]) / (HIGH - LOW)


@pytest.mark.parametrize("seed", range(77))
def test_release_exhaustive(seed):
    rng = np.random.default_rng(seed)
    n = seed % 7
    p = rng.integers(0, 21, n) / 20
    e = rng.integers(0, 21) / 20
    m = menu(p, e)
    v = m.exposure
    assert np.allclose([m.value(), v.returned, v.charge], full_area(m), rtol=0, atol=1e-12)
    hit, w = brute_actions(m)
    for t in (0.0, LOW, MID, HIGH, 0.9, 1):
        a = np.sort(hit - t * w)[::-1]
        assert gap(p, e, t) == pytest.approx(a[0] - a[1] if n else np.inf, abs=1e-12)
        idx = m.shown(t)
        assert a[0] == pytest.approx((p[idx].sum() if len(idx) else e) - t * max(1, len(idx)))
    assert m.decision(HIGH) <= m.decision(MID) <= m.decision(LOW)
    other = menu(rng.uniform(size=n + 3), rng.uniform())
    assert m.shift(other) >= 0
    assert m.shift(m) == 0
    assert m.value(set()) == pytest.approx(v.silence - v.charge)
    assert m.counts(set(m.names))[1] == pytest.approx(v.returned)
    assert m.counts({"x"})[0] == 0
    with pytest.raises(ValueError):
        other.shift(m)


def test_triangles():
    init = menu([0.7, 0.3, 0.4, 0.45], 0.2)
    new = menu([0.9, 0.45, 0.5, 0.21], 0.1)
    assert init.shift(new) == pytest.approx(
        np.sum((init.p[1:] - new.p[1:]) ** 2) / (2 * (HIGH - LOW))
    )
    assert init.shift(new) == pytest.approx(new.shift(init))


def test_silence():
    m = menu([0.4, 0.39], 0.5)
    assert np.allclose(m.release, [0.29, 0.29])
    assert m.exposure.silence == pytest.approx(0.7)
    assert np.allclose(m.exposure.shown, 0.3)
    assert m.decision(MID) == frozenset()
    assert m.decision(LOW) == frozenset(m.names)
    assert np.allclose(m.signals(), [1.29, 0.4 * 0.6 + 0.39 * 0.61 + 0.25, 0.29 - 0.35])
    with pytest.raises(ValueError):
        integrate(np.ones(1), 2, 1)
    with pytest.raises(ValueError):
        menu([1.2], 0.01)
    with pytest.raises(ValueError):
        gap([0.5], -1)
