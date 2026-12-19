import numpy as np
import pytest
from scipy.linalg import expm

from src.native import extension
from src.spectrum import FLOOR, TIMES, Spectrum, direct, probes


@pytest.mark.parametrize("m,d", [(3, 1), (3, 3), (7, 4), (8, 7), (27, 9), (20, 21), (97, 64)])
@pytest.mark.parametrize("compact", [False, True])
def test_spectral_matrix(m, d, compact):
    rng = np.random.default_rng(m * 73 + d)
    x = rng.normal(size=(m, d))
    q = rng.normal(size=d)
    field = Spectrum.write(x, compact=compact)
    np.testing.assert_array_equal(field.book.dtype, np.dtype("f" if compact else "d"))
    assert field.bytes > 0
    q0 = field.ask(q)
    ids = rng.permutation(m)
    y = q0.read(ids)
    np.testing.assert_array_equal(
        y, np.concatenate([q0.read(i) for i in np.array_split(ids, 3)], 1)
    )
    np.testing.assert_array_equal(y[:3], field.ask(q, False, False).read(ids, False, False))
    np.testing.assert_array_equal(y[:6], field.ask(q, False).read(ids, False))
    # On a single decaying eigenmode the floor can cause the direct acceleration
    # to be tiny, so compare with a mixed absolute/relative tolerance.
    np.testing.assert_allclose(
        y, direct(x, q)[:, ids], rtol=2e-6 if compact else 1e-10, atol=5e-6 if compact else 2e-9
    )
    a, mo = field.moments(q, [*TIMES, *TIMES], [0, 0, 0, 1, 1, 1])
    v = x @ field.basis @ a.T
    np.testing.assert_allclose(mo.mean, v.mean(0), atol=2e-11)
    np.testing.assert_allclose(mo.centered, (v - v.mean(0)).T @ (v - v.mean(0)), atol=1e-8)
    np.testing.assert_allclose(y[:3].T, v[ids, :3], rtol=3e-6, atol=5e-6)
    if m < 30:
        h = x @ x.T / np.linalg.norm(x, 2) ** 2
        for j, t in enumerate(TIMES):
            final = expm(-t * h) @ x @ q
            np.testing.assert_allclose(final, v[:, j], atol=3e-10)
            np.testing.assert_allclose(-h @ final, v[:, j + 3], atol=3e-10)
    if not compact:
        z = y[3:6]
        dz = y[6:]
        np.testing.assert_allclose(dz.mean(1), 0, atol=1e-10)
        keep = q0.sd > FLOOR
        np.testing.assert_allclose((z * dz).mean(1)[keep], 0, atol=1e-10)


@pytest.mark.parametrize("width", [2, 3, 7, 22])
def test_z_rate_and_cauchy(width):
    rng = np.random.default_rng(width)
    x = rng.standard_normal((53, width))
    q = rng.standard_normal(width)
    t = np.array([0.3, 1.3, 3.0, 5.0])
    h = 1.0e-5
    book = Spectrum.write(x, t, compact=False)
    r = book.ask(q)
    full = r.read(np.arange(len(x)))
    lo, hi = [direct(x, q, t + step * h)[4:8] for step in (-1, 1)]
    np.testing.assert_allclose(full[8:], (hi - lo) / (2 * h), rtol=3.0e-6, atol=1.0e-8)
    c, rem = book.moments(q, t, [1] * 4)
    whole = book.book @ c.T
    remain = whole
    w = rng.normal(size=len(t))
    for _ in range(len(x)):
        assert rem.size == len(remain)
        np.testing.assert_allclose(rem.mean, remain.mean(0), atol=1e-12)
        np.testing.assert_allclose(
            rem.centered, (remain - rem.mean).T @ (remain - rem.mean), atol=1e-10
        )
        lo, hi = rem.range(w)
        assert np.all((remain @ w >= lo - 1e-10) & (remain @ w <= hi + 1e-10))
        if rem.size == 1:
            assert lo == hi
            with pytest.raises(ValueError):
                rem.reveal(remain[0])
            break
        # A Householder map fixing the constant vector realizes the sharp endpoint.
        a = (remain - rem.mean) @ w
        z = np.eye(len(a))[0] - 1 / len(a)
        if np.linalg.norm(a) > 0:
            s = a / np.linalg.norm(a) - z / np.linalg.norm(z)
            if np.linalg.norm(s) > 1e-9:
                s /= np.linalg.norm(s)
                moved = remain - 2 * np.outer(s, s @ remain)
                np.testing.assert_allclose(moved[0] @ w, hi, atol=1e-9)
                np.testing.assert_allclose(remain.T @ remain, moved.T @ moved, atol=1e-9)
                np.testing.assert_allclose(moved.mean(0), rem.mean, atol=1e-9)
        rem = rem.reveal(remain[0])
        remain = remain[1:]


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
def test_samples(n):
    t = np.arange(n) * 1.5
    r = np.linspace(0, 1, n)
    f = probes(r, t, np.zeros(n, int))
    u = np.random.default_rng(n).normal(size=n)
    np.testing.assert_allclose(np.linalg.solve(f, f @ u), u, atol=1e-7)
    if n > 1:
        v = np.linalg.svd(f[:-1])[-1][-1]
        np.testing.assert_allclose(f[:-1] @ u, f[:-1] @ (u + v), atol=1e-11)
        assert np.abs(f[-1] @ v) > 1e-11


def test_constant_floor_and_invalid():
    x = np.ones((20, 4))
    field = Spectrum.write(x, compact=False)
    np.testing.assert_allclose(field.ask(np.zeros(4)).read([0]), 0, atol=1e-9)
    np.testing.assert_allclose(field.ask(np.ones(4)).read([0])[3:], 0, atol=5e-8)
    for cand in (np.zeros((4, 4)), np.ones((0, 3)), np.inf * x, np.ones(1)):
        with pytest.raises(ValueError):
            Spectrum.write(cand)
    for cand in ([-1], [20], [0.2], [], np.array([[2]], "i")):
        with pytest.raises(ValueError):
            field.ask(np.ones(4)).read(cand)
    for a, b in (([0.0], [1.0]), ([0.0], [-1]), ([-1.0], [1]), ([0.0, 1.0], [2])):
        with pytest.raises(ValueError):
            probes(np.array([1.0, 0.0]), a, b)
    with pytest.raises(ValueError):
        field.projection(np.array([1.0]))
    with pytest.raises(ValueError):
        field.ask(np.ones(4), True, False)
    ext = extension("spectrum")
    for a in ((-1,), (20,), (), (1, 21)):
        with pytest.raises(ValueError):
            ext.observe(field.book, np.array(a, "i"), np.ones((3, 4)))
    with pytest.raises(ValueError):
        ext.observe(field.book, np.array([1], "i"), np.ones((3, 5)))
