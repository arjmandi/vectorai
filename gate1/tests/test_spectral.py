import numpy as np
import pytest
import spectral as s


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 16, 420])
def test_basis(count):
    rng = np.random.default_rng(42 + count)
    z = rng.normal(size=(s.M * count, 24))
    y = s.transform(z)
    np.testing.assert_allclose(s.synthesize(y), z, atol=2e-13)
    np.testing.assert_allclose(np.sum(y * y), np.sum(z * z), rtol=1e-13)


@pytest.mark.parametrize("family", s.FAMILIES)
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8])
def test_record(family, bits):
    rng = np.random.default_rng(159)
    k = s.choices(99, 1018, bits)
    h = rng.normal(size=(99, 24))
    ids = np.argsort(np.linalg.norm(s.transform(h), axis=1))[-k:]
    theta = rng.normal(size=(k, 24))
    data = s.encode(theta, ids, 99, 1018, bits, family, 0)
    assert len(data) == 1018
    f, n, a, b = s.read(data)
    assert (f, n) == (family, 99)
    assert np.array_equal(a, np.sort(ids))
    assert s.encode(b, a, n, 1018, bits, f, 0) == data
    assert np.isfinite(s.solve(data)).all()
    for j in (0, 32, -1):
        bad = bytearray(data)
        bad[j] ^= 1
        with pytest.raises(ValueError):
            s.read(bad)


def test_coupling_and_skew():
    x = np.zeros((90, 24))
    x[0, 0] = 1
    assert np.linalg.norm(s.field(x)[-1]) > 1e-4
    assert np.linalg.norm(s.field(x, True)[-1]) == 0
    a = x.copy()
    b = np.roll(a, 1, axis=1)
    assert abs(np.sum(s.field(a) * b - s.field(b) * a)) > 0.2


def test_certificate():
    assert 0 < s.BOUND < 0.75
    rng = np.random.default_rng(103)
    target = rng.normal(size=(45, 24))
    for ids in (np.arange(45), np.arange(3, 37)):
        theta = s.inverse(target, ids, "ode", steps=14)
        recovered = s.endpoint(s.expand(theta, ids, 45), "ode", reference=True)
        assert np.linalg.norm(s.transform(target - recovered)[ids]) < 2e-5
        a = rng.normal(size=theta.shape)
        alt = s.endpoint(s.expand(theta + a, ids, 45), "ode", reference=True)
        assert 2 * s.A - s.B < np.linalg.norm(alt - recovered) / np.linalg.norm(a) < s.B
        if len(ids) == 45:
            np.testing.assert_allclose(recovered, target, atol=2e-6)


def test_bound():
    rng = np.random.default_rng(314)
    n = 99
    h = rng.normal(size=(n, s.D))
    other = rng.normal(size=h.shape)
    assert np.linalg.norm(s.field(h) - s.field(other)) <= s.L * np.linalg.norm(h - other)
