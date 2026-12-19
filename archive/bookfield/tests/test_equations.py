import numpy as np
import pytest
import torch

from experiments.attention import potential, replicator
from experiments.compress_head import compress
from src.attention_flow import integrate, mass, probability, read_head, velocity
from src.field import (
    RHO,
    WEIGHTS,
    analytic,
    basis,
    exact_coeff,
    exact_root,
    generate,
    load,
    solve_grid,
)
from src.memory import chapter_groups, coefficients, rotation, unit
from src.memory import pack as pack_coeff
from src.scale import elapsed, scaled_table
from src.tokenflow import cases, index, pack, table, unpack

torch.set_num_threads(3)


def test_gradient_and_replicator():
    g = torch.Generator().manual_seed(151)
    q, k, v = [
        torch.randn(shape, dtype=torch.double, generator=g) for shape in [(3, 6), (17, 6), (17, 9)]
    ]
    scores = q @ k.T / np.sqrt(6)
    target = scores.softmax(-1) @ v
    torch.testing.assert_close(potential(q, k, v), target, atol=2e-14, rtol=0.0)
    torch.testing.assert_close(replicator(scores, 128) @ v, target, atol=2e-8, rtol=0.0)
    perm = torch.randperm(len(k), generator=g)
    torch.testing.assert_close(potential(q, k[perm], v[perm]), target)
    assert not torch.allclose(potential(q, k, -v), target)


def test_scaled_attention_identity():
    x = np.array([[[1.0, -5.0, 0.0], [8.0, 8.0, 8.0]], [[4.0, 4.0, 2.0], [1.0, 2.0, 3.0]]])
    g = x.max(-1, keepdims=True) - x
    y = mass(np.tanh(g / 8))
    np.testing.assert_allclose(y, np.exp(-g), atol=1e-14)
    np.testing.assert_allclose(y / y.sum(-1, keepdims=True), probability(x, 33, "softmax"))
    np.testing.assert_allclose(probability(x, 2, "grid"), 1 / 3, atol=1e-12)
    np.testing.assert_allclose(
        probability(x, 129, "grid"), probability(x, 33, "softmax"), atol=0.0001
    )
    np.testing.assert_allclose(probability(x, 33, "ddim").sum(-1), 1.0, atol=1e-12)
    d = np.linspace(0, 20, 33, dtype="f")
    assert abs(integrate(velocity(d, 129, False)) - np.tanh(d / 8)).max() < 5e-5


def test_counted_cells_exact_on_equal_keys():
    rng = np.random.default_rng(42)
    query = rng.normal(size=(11, 4))
    k = np.repeat(rng.normal(size=(3, 4)), [4, 2, 7], axis=0)
    v = rng.normal(size=(len(k), 5))
    groups = [np.arange(4), np.arange(4, 6), np.arange(6, 13)]
    packed = compress(k, v, groups)
    ref = read_head(query, k, v, np.ones(len(k)), mode="softmax")
    approx = read_head(query, **packed, mode="softmax")
    np.testing.assert_allclose(ref, approx, atol=1e-12)


def test_gradient_descent_and_certificate():
    rng = np.random.default_rng(54)
    params = rng.uniform(-2.5, 2.5, (300, 4))
    z = rng.uniform(-1, 1, len(params))

    def energy(x):
        return x**2 / 2 - (np.log(np.cosh(params + RHO * x[:, None])) @ WEIGHTS.astype("d")) / RHO

    numerical = -(energy(z + 1e-5) - energy(z - 1e-5)) / 2e-5
    np.testing.assert_allclose(analytic(params, z), numerical, atol=2e-9)
    root = exact_root(params)
    assert abs(analytic(params, root)).max() < 1e-7
    g = generate(load(), params) @ basis(33)
    approx = solve_grid(g)
    err = abs(approx - root)
    assert np.all(err <= abs(analytic(params, approx)) / (1 - RHO) + 1e-6)
    assert err.mean() < 0.01
    truth = analytic(params[:, None, :], np.linspace(-1, 1, 33))
    assert np.all(np.diff(truth, axis=-1) < 0)
    assert np.max(abs(exact_coeff(params) @ basis(33) - truth)) < 2e-6
    with pytest.raises(ValueError):
        basis(1)


def test_contextual_and_sign_tables():
    rng = np.random.default_rng(1023)
    for n in (1, 3):
        x = rng.integers(0, 2**n, (35, 384), dtype="u1")
        assert np.array_equal(unpack(pack(x, n), n, 384), x)
        assert np.array_equal(
            cases(n)[index(x, n)][:, :, 0], np.linspace(-1.0, 1.0, 2**n, dtype="f")[x]
        )
    assert np.array_equal(np.sign(table(1)), cases(1)[:, 0])
    assert np.all(abs(table(1)) > 0.3)


def test_address_codes_and_edges():
    r = rotation()
    np.testing.assert_allclose(r.T @ r, np.eye(384), atol=1e-6)
    x = unit(np.random.default_rng(33).normal(size=(16, 384)))
    packed = pack_coeff(x @ r)
    assert packed.shape == (16, 192)
    assert np.mean(np.sum(unit(coefficients(packed)) * (x @ r), axis=-1)) > 0.98
    c = np.array([1] * 12 + [2] * 3 + [3] * 5)
    groups = chapter_groups(c, 4)
    assert np.array_equal(np.concatenate(groups), np.arange(len(c)))
    assert all(len(set(c[g])) == 1 and len(g) <= 4 for g in groups)


def test_resolution_gate_and_phase_counterexample():
    ell = np.arange(7)
    for j in range(7):
        z, t = scaled_table(2**j)
        np.testing.assert_allclose(t, (ell <= j).astype(float), atol=1e-12)
        assert np.array_equal(abs(z).min(1) > 0.1, ell <= j)
        assert (z[ell > j] == 0).all()
        assert (np.sign(z[ell <= j]) == cases(1)[:, 0]).all()
    np.testing.assert_allclose(elapsed(ell, 3), 1, atol=1e-12)
    assert np.isclose(elapsed(ell, 1, 0.5)[1], 2.0)
