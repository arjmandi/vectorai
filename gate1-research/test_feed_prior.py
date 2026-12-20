"""Tests against a nonlinear two-site directed transfer and the actual attention law."""

import numpy as np
import pytest
import torch
from feed_prior import INNER, MIX, MU, MU2, NEW, NU, OUTER, predict, static
from prior_lag import measure
from sign_forecast import evidence
from test_sign_refresh import synthetic


def test_integrals():
    u, w = np.polynomial.legendre.leggauss(32)
    t = (1 + u) / 2
    mass = 0.5 * w * np.exp(t) / np.expm1(1.0)
    h = -np.expm1(-t)
    np.testing.assert_allclose(
        [MU, MU2, NU],
        [mass @ h, mass @ (h * h), mass @ (h - t * np.exp(-t))],
        rtol=3e-15,
        atol=2e-15,
    )
    np.testing.assert_allclose([MIX * OUTER, MIX * OUTER**2, MIX * OUTER * INNER], [MU, MU2, NU])
    assert 0 < INNER < OUTER < 1 and 0 < MIX < 1


def test_order():
    # z0=0, baseline f(0)=a, gain eps on both sites.
    a = np.array([0.7, 0.3])
    J = np.array([[0.0, -0.5], [1.0, 0.0]])

    def f(x):
        return a + J @ x + x[::-1] ** 2

    def err(eps):
        def F(x):
            return f(eps * x)

        b = np.zeros(2)
        ref = a + eps * MU * (J @ a) + eps**2 * (NU * (J @ J @ a) + MU2 * a[::-1] ** 2)
        return np.array([np.linalg.norm(static(F, b, s) - ref) for s in ("pair", "triple")])

    np.testing.assert_allclose(err(0.01) / err(0.005), [4, 8], rtol=0.03)
    with pytest.raises(ValueError):
        static(f, a, "unlisted")


@pytest.mark.parametrize("name", NEW)
def test_feed(name):
    m, p, w, blank, pkt, public = synthetic()
    seq = evidence(w, p, 43)
    obs = m.attach(seq[0])
    x = predict(m, name, m.start, obs)
    y = predict(m, name, m.start * 0, obs)
    assert torch.equal(x, y)
    assert torch.isfinite(x).all()
    assert x[~m.model.valid].count_nonzero() == 0
    r = measure(m, name, seq, update=predict)
    expected = dict(
        restart_single=1,
        restart_stack=4,
        pair=2,
        pair_half=2,
        pair_full=2,
        triple=3,
        triple_half=3,
        chain4=4,
    ).get(name, 8)
    assert r["calls"] == expected * len(seq)
    if name == "pair_full":
        first = m.transfer(m.start, obs)
        torch.testing.assert_close(x, m.transfer(first, obs))
