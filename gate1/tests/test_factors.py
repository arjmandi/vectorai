from itertools import product

import factor_code as fc
import numpy as np
import pytest
import spectral as law
from interaction_gap import energy, gains, linear_response


def fixture():
    rng = np.random.default_rng(42)
    a = rng.permutation(list(product(range(3), range(4), range(5))))
    return np.column_stack([fc.canonical(x) for x in a.T])


@pytest.mark.parametrize("s", [12, 21, 60, 420])
def test_membership_roundtrip(s):
    rng = np.random.default_rng(s)
    for k in range(2, 13):
        for x in [np.arange(s) % k, rng.integers(0, k, s), np.arange(s) % 2]:
            labels = fc.canonical(x)[:, None]
            if labels.max() == 0:
                continue
            assert np.array_equal(fc.canonical(89 - labels), labels[:, 0])
            assert fc.period(labels[:, 0]) == min(
                p for p in range(1, s + 1) if np.array_equal(labels[p:], labels[:-p])
            )
            blob = fc.labels_to_bytes(labels)
            assert np.array_equal(fc.bytes_to_labels(blob, s, 1), labels)
            with pytest.raises(ValueError):
                fc.bytes_to_labels(blob[:-1], s, 1)
            with pytest.raises(ValueError):
                fc.bytes_to_labels(blob + b"1", s, 1)


def test_basis():
    for labels in [fixture(), np.empty((20, 0), int), np.tile(np.arange(4), (7, 1)).T]:
        b = fc.Grid(labels)
        np.testing.assert_allclose(b.matrix.T @ b.matrix, np.eye(b.matrix.shape[1]), atol=1e-12)
        i = np.arange(0, b.count, 2)
        theta = np.random.default_rng(290).normal(size=(len(i), law.D))
        np.testing.assert_allclose(b.analyze(b.expand(i, theta))[i], theta, atol=1e-12)


@pytest.mark.parametrize("family", law.FAMILIES)
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 8])
def test_round_trip(bits, family):
    b = fc.Grid(fixture())
    n = b.n
    y = np.random.default_rng(3).normal(0, 0.12, (n, 24))
    idx = np.arange(b.capacity(975, bits))
    theta = b.fit(y, idx, family)
    wire = fc.encode(b, idx, theta, family, bits, 975, 6)
    assert len(wire) == 975
    rounded = fc.quantize(theta, bits)[1]
    z = fc.solve(wire)
    np.testing.assert_allclose(z, law.endpoint(b.expand(idx, rounded), family), atol=1e-13)
    for i in [3, 11, 47, 82, 974]:
        bad = bytearray(wire)
        bad[i] ^= 7
        with pytest.raises(ValueError):
            fc.solve(bytes(bad))
    with pytest.raises(ValueError):
        fc.solve(wire, y)


def test_equivariance():
    rng = np.random.default_rng(675)
    s = 13
    p = rng.permutation(s)

    def reorder(y):
        return y.reshape(s, law.M, -1)[p].reshape(y.shape)

    c = rng.normal(size=(s * law.M, law.D))
    np.testing.assert_allclose(
        law.endpoint(reorder(c), "ode"), reorder(law.endpoint(c, "ode")), atol=1e-13
    )


def test_error_accounting_and_derivative():
    b = fc.Grid(fixture())
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(b.count, 32, replace=False))
    y = rng.normal(size=(b.n, 24))

    def project(x):
        return b.expand(idx, b.analyze(x)[idx])

    e = y - project(y)
    assert gains(y, project(y), project)["benefit"] == pytest.approx(0, abs=1e-10)
    assert gains(y, y, project)["benefit"] == pytest.approx(energy(e))
    assert gains(y, project(y) - e, project)["benefit"] == pytest.approx(-3 * energy(e))

    def forward(epsilon):
        base = project(y)
        c = base / law.A

        def run():
            h = np.zeros_like(y)

            def rhs(x):
                return c - law.LAMBDA * x + epsilon * law.field(x)

            for _ in range(8):
                a = rhs(h)
                d = rhs(h + a / 16)
                k = rhs(h + d / 16)
                t = rhs(h + k / 8)
                h += (a + 2 * d + 2 * k + t) / 48
            return h

        for _ in range(3):
            c += (base - project(run())) / law.A
        return run()

    plus, minus = forward(0.001), forward(-0.001)
    derivative = (plus - minus) / 0.002
    analytic = linear_response(y, project)
    assert np.linalg.norm(analytic) > 1e-3
    assert np.linalg.norm(analytic - derivative) / np.linalg.norm(analytic) < 2e-5
