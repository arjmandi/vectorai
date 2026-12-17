import numpy as np
import pytest

from src.bend import (
    DIM,
    GUARD,
    ORDER,
    PIECES,
    RANK,
    SIZE,
    TRIALS,
    Source,
    arrays,
    coefficients,
    compile_curve,
    enclose,
    halves,
    load,
    local_raw,
    location,
    nodes,
    save,
    vertices,
    weights,
)
from src.orient import normalize


def source(seed, n):
    rng = np.random.default_rng(seed)
    v = normalize(rng.normal(size=(n, DIM)))
    mass = rng.integers(1, 200, n)
    logit = rng.uniform(-3.0, 3.0, n)
    if seed % 3 == 0:
        logit[:] = 1.0
    elif seed % 3 == 1:
        logit[::2] = -3.0
        logit[1::2] = 3.0
    return Source(v, mass, logit)


def test_weights():
    i, w = location(np.linspace(0, 4, 321))
    assert i.min() == 0 and i.max() == PIECES - 1
    assert np.min(w) >= 0 and w[0, 0] == w[-1, -1] == 1.0
    np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-14)
    v = np.random.default_rng(103).normal(size=(ORDER, RANK + 1))
    a, b = halves(v)
    x = np.arange(201) / 200
    np.testing.assert_allclose(weights(x) @ a, weights(0.5 * x) @ v, atol=1e-14)
    np.testing.assert_allclose(weights(x) @ b, weights(0.5 + 0.5 * x) @ v, atol=1e-14)


@pytest.mark.parametrize("seed", range(6))
def test_every_prefix(seed):
    c = source(seed, (1, 2, 4, 23, 163, 703)[seed])
    t = np.linspace(0, 4, 321)
    z = normalize(np.random.default_rng(seed).normal(size=(len(t), DIM)))
    f = c.full(t)
    z[::4] = f[::4]
    z[1::4] = -f[1::4]
    true = np.einsum("ij,ij->i", f, z)
    record = compile_curve(c)
    _, lo, hi = record.depths(t, z)
    assert np.all(lo <= true[:, None] + 1e-12) and np.all(hi >= true[:, None] - 1e-12)
    ctrl, eta = vertices(c)
    assert 0 <= eta < 4.11e-8
    for j in range(PIECES):
        x = np.linspace(0, 1, 41)
        error = np.linalg.norm(weights(x) @ ctrl[j] - local_raw(c, j, x), axis=1)
        assert np.max(error) <= eta + GUARD
        for sign in (-1, 1):
            query = sign * f[40 * j + 23]
            exact = f[40 * j : 40 * j + 41] @ query
            for k in (1, 2, RANK):
                for v, interval in [
                    (record.controls[j], exact),
                    *zip(halves(record.controls[j]), [exact[:21], exact[20:]], strict=True),
                ]:
                    a, b = enclose(v, record.basis @ query, k)
                    assert interval.min() >= a - 1e-12 and interval.max() <= b + 1e-12


def test_one_constant_and_one_vanishing_projection():
    c = source(3, 10)
    r = compile_curve(c)
    v = r.controls[3]
    assert enclose(v, r.basis @ -c.full([2])[0])[0] == -1.0
    assert enclose(np.zeros_like(v), np.zeros(RANK)) == (-1.0, 1.0)
    r.controls[:, :, :-1] = 0.0
    _, lo, hi = r.depths([0.0], c.full([0.0]))
    assert np.all(lo == -1) and np.all(hi == 1)


def test_payload(tmp_path):
    cs = [source(8, 24), source(37, 45)]
    a, p = arrays(cs)
    f = tmp_path / "curves.bin"
    save(f, a, p)
    assert f.stat().st_size == 2 * SIZE == 33792
    x, y = load(f)
    np.testing.assert_array_equal(x, a)
    np.testing.assert_array_equal(y, p)
    f.write_bytes(f.read_bytes()[:-1])
    with pytest.raises(ValueError):
        load(f)
    p[0, 0, 0, -1] = -1
    with pytest.raises(ValueError):
        save(f, a, p)


def test_unit_comparison():
    cs = [source(11, 33), source(14, 53)]
    for k in TRIALS:
        coef = coefficients(cs, k)
        assert coef.nbytes <= 2 * SIZE
        t = [1.0] if k == 1 else nodes(k)
        design = np.polynomial.chebyshev.chebvander(np.asarray(t) * 0.5 - 1, k - 1)
        for c, m in zip(cs, coef, strict=True):
            np.testing.assert_allclose(design @ m, c.full(t), atol=1e-7)
