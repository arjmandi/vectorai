from types import SimpleNamespace

import numpy as np

from src.chervil_field import (
    EPS_LOG,
    METHODS,
    NONE,
    PRIMARY,
    Law,
    addresses,
    decide,
    equations,
    geometry,
    solution,
    threshold,
    unit_mass,
)


def toy():
    src = np.array([[0, 1, 7, 1, 7], [1, 3, 7, 3, 7], [2, 9, 13, 9, 13]])
    p = np.array([[0.4, 0.65, 0.002, 0.001], [0.35, 0.2, 0.01, 0.01], [0.05, 0.05, 0.01, 0.00]])
    q = np.array([[0.2, 0.3], [0.4, 0.45], [0.45, 0.49]])
    return SimpleNamespace(
        src=src,
        ids=np.arange(20),
        cs=np.array([[1, 7, 1], [3, 7, 0], [9, 13, 1]]),
        pc=np.stack([p, p], axis=1),
        ps=np.stack([q, q], axis=1),
        father=np.array([0, 1, 2]),
        unit=(((4, 6),), ((4, 6),), ((10, 11),)),
        primary=np.ones(3, bool),
        raw=np.array([[0.8, -1.0], [0.6, 0.5], [1.0, 2.0]]),
        prob=np.ones((3, 3)) * 0.4,
    )


def test_law():
    e = toy()
    index, children, k = geometry(e)
    assert index.tolist() == [0, 0, 1] and children.tolist() == [0, 2, -2, -3, -1]
    assert k[:3, :2].tolist() == [[1, 0], [1, 0], [0, 1]]
    law = Law.make(e, "field")
    assert law.secondary[0] == 0.4
    direct = law.p[:, None] * law.q * k
    assert np.allclose(law.measures("product")[0], direct / direct.sum())
    assert np.isclose(law.measures("independent")[0].sum(), 1)
    ix, v, diag = decide(e)
    assert ix.shape == v.shape == (len(METHODS), 2) and np.isfinite(v).all()
    assert diag[1] <= EPS_LOG and diag[3] <= EPS_LOG
    assert addresses(e, ix)[METHODS.index("raw_16")] == ((9, 13), ((10, 11),))
    assert ix[METHODS.index(PRIMARY), 0] in (0, 1)


def test_residual_certificate_and_kl():
    rng = np.random.default_rng(42)
    for c in (0.5, 0.8):
        for a, b in [(11, 31), (3, 3), (1, 3), (5, 1)]:
            k = (rng.random((a, b)) < 0.2).astype(float)
            k[:, -1] = 1
            k[-1] = 0.05
            p = unit_mass(rng.random(a - 1))
            q = unit_mass(rng.random(b - 1))
            u, v, it, err = solution(p, q, k, c)
            x = np.zeros_like(p)
            y = np.zeros_like(q)
            for _ in range(250):
                x, y = equations(p, q, k, x, y, c)
            assert max(abs(u - x).max(), abs(v - y).max()) <= err + 1.0e-13
            joint = p[:, None] * q * k * np.exp(u[:, None] + v)
            cost = c / (1 - c)
            dual = (
                u[:, None]
                + v
                + cost * (np.log(joint.sum(1) / p)[:, None] + np.log(joint.sum(0) / q))
            )
            assert abs(dual[k > 0]).max() < 1.0e-7 and it > 0


def test_threshold_intact_ties():
    x = np.array([1.0, 1.0, 0.4, 0.3, NONE])
    y = np.array([1, 0, 1, 0, 0], bool)
    offer = x > NONE
    assert threshold(x, y, 2, offer) == 0.4
    assert threshold(x, y, 0, offer) > 1
    assert threshold(x, np.zeros_like(y), 2, offer) > 1
    # Tied precision and recall score at one and four offers. Prefer one.
    assert threshold(np.arange(4.0)[::-1], np.array([1, 0, 0, 1]), 2, np.ones(4, bool)) == 3.0
