import numpy as np
import pytest

from src.brush import Drawing, gauss
from src.conserve import ScalarGrid, positions, refine
from src.conserve_curve import Teacher, energy, grid, theta
from src.flip_price import crossing
from src.review_gradient import evaluate


@pytest.mark.parametrize("seed", range(56))
def test_precise_polynomials(seed):
    rng = np.random.default_rng(seed)
    m = [1, 2, 7, 8, 15, 32, 55][seed % 7]
    n = 1 + seed % 5
    k = 1 + seed % 10
    coeff = rng.random((n, k, m))
    actual = Drawing(coeff)
    exact = Teacher.from_samples(actual.gradient(0.5 + 0.5 * np.cos(theta(m))))
    probes = np.r_[0, rng.random(8), 0.5, 1]
    derivative, gain = exact.read(probes)
    np.testing.assert_allclose(derivative, actual.gradient(probes), rtol=0, atol=5e-14)
    np.testing.assert_allclose(gain, actual.trajectory(probes), rtol=0, atol=5e-14)
    np.testing.assert_allclose(gain[:, -1], actual.integral(), rtol=0, atol=5e-14)
    x, w = grid(1 + seed % 8, m - 1)
    t, weight = gauss(m)
    base = energy(actual.gradient(t), 0, weight)
    np.testing.assert_allclose(energy(exact.read(x)[0], 0, w), base, rtol=0, atol=2e-13)


@pytest.mark.parametrize("seed", range(44))
def test_component_trajectory(seed):
    rng = np.random.default_rng(12843 + seed)
    m = [1, 3, 7, 16, 31, 32][seed % 6]
    p = rng.dirichlet(np.full(m + 1, 0.1 + seed % 3), size=3)
    p[1] = 1 / (m + 1)
    p[2] = 0.0
    p[2, 0] = 0.42
    p[2, -1] = 0.58
    a, b = rng.dirichlet(np.ones(4), size=2)
    if seed % 3 == 2:
        a = np.array([0.0, 0.5, 0.25, 0.25])
        b = np.array([0.1, 0.3, 0.6, 0.0])
    truth = Teacher.from_law(p, a, b)
    t = np.r_[0, rng.random(10), 1]
    ref, dg = evaluate(p, a, b, np.repeat(t[:, None], m, axis=1))
    g, z = truth.read(t)
    np.testing.assert_allclose(g, dg, rtol=0, atol=1e-12)
    np.testing.assert_allclose(z.sum(2), ref - ref[:, [0]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(z[:, -1], crossing(p, a, b), rtol=0, atol=1e-12)
    model = Drawing(rng.uniform(size=(3, m, m)) * p[:, :-1, None])
    prev = initial = None
    for parts in (1, 2, 4, 8):
        obj = ScalarGrid(m, a, b, positions(parts))
        res = refine(model, *obj.partition(p))
        x, w = grid(parts, m - 1)
        actual, _ = truth.read(x)
        before = energy(model.gradient(x), actual, w)
        after = energy(res.read(x)[0], actual, w)
        np.testing.assert_allclose(
            before - after, (res.change**2).sum(1) * m / parts, atol=1e-12, rtol=0
        )
        final = res.read([1])[1][:, 0]
        if prev is not None:
            np.testing.assert_allclose(final, initial, atol=1e-12, rtol=0)
            assert np.max(after - prev) < 1e-12
        prev = after
        initial = final
        for means in ("legal", "signed"):
            guess = res.read(positions(parts), means)[1].sum(2)
            np.testing.assert_allclose(
                guess, truth.read(positions(parts))[1].sum(2), rtol=0, atol=1e-12
            )


def test_errors():
    for value in (np.zeros(1), np.array([[[np.nan]]]), np.zeros((2, 0, 9))):
        with pytest.raises(ValueError):
            Teacher.from_samples(value)
    with pytest.raises(ValueError):
        grid(0)
    with pytest.raises(ValueError):
        Teacher.from_samples(np.ones((2, 5, 4))).read([1.1])
