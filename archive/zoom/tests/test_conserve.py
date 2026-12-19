from itertools import product

import numpy as np
import pytest

from src.brush import Drawing, gauss
from src.conserve import ScalarGrid, positions, project, refine
from src.discount_curve import discounts
from src.flip_price import crossing
from src.review_gradient import evaluate


def instance(seed):
    rng = np.random.default_rng(seed)
    n = seed % 4 + 1
    law = rng.integers(0, 3, size=(2, 1 + seed % 3)).astype(float)
    law[0, 0] += 1
    law[1, -1] += 1
    a, b = law / law.sum(1, keepdims=True)
    p = rng.integers(0, 6, size=n + 1).astype(float)
    p[-1] += 1
    return n, p / p.sum(), a, b, seed % 7 + 1


def slow(p, a, b, check, k):
    n = p.size - 1
    hypotheses = p[:, None]
    for i, yes in enumerate(check):
        if yes:
            chance = np.tile(a, (n + 1, 1))
            chance[i] = b
            hypotheses = (hypotheses[:, :, None] * chance[:, None, :]).reshape(n + 1, -1)
    return (np.sort(hypotheses[:-1], axis=0)[::-1][:k].sum(1) * discounts(k)[:n]).sum()


@pytest.mark.parametrize("seed", range(140))
def test_fourier_equals_enumerated_conditional_actions(seed):
    n, p, a, b, k = instance(seed)
    times = np.array([0, 0.1, 0.49, 0.5, 0.75, 0.9, 1.0])
    ref = np.zeros(len(times))
    opening = np.zeros(n)
    v0 = slow(p, a, b, [0] * n, k)
    for check in product((False, True), repeat=n):
        u = slow(p, a, b, check, k)
        w = sum(check)
        ref += u * (times**w) * ((1 - times) ** (n - w))
        if w == 1:
            opening[check.index(True)] = u - v0
    grid = ScalarGrid(n, a, b, times, k)
    base, initial, total = grid.solve(p[None, :])
    assert abs(base[0] - v0) < 1e-13
    np.testing.assert_allclose(initial[0], opening, rtol=0, atol=2e-13)
    np.testing.assert_allclose(total[0], ref, rtol=0, atol=2e-13)
    # A total-only path can omit the unreviewed atoms entirely.
    single = ScalarGrid(n, a, b, k=k)
    assert abs(single.solve(p[None, :])[2][0, 0] - ref[-1]) < 2e-13


@pytest.mark.parametrize("seed", range(50))
def test_sweep_conservation_and_permutation(seed):
    rng = np.random.default_rng(seed)
    n = [1, 3, 7, 10, 16, 19, 20, 31, 32, 63][seed % 10]
    p = rng.dirichlet(np.ones(n + 1) * 0.4, size=5)
    p[0] = 1 / (n + 1)
    p[1] = 0.0
    p[1, -1] = 1.0
    p[2] = 0.0
    p[2, 0] = 1.0
    k = [1, 5, 10, 15][seed % 4]
    a, b = rng.dirichlet(np.ones(7), size=2)
    if seed % 3 == 0:
        a = np.array([0.5, 0.25, 0.25, 0])
        b = np.array([0.0, 0.3, 0.3, 0.4])
    times = np.r_[0.0, rng.random(2), 0.5, 1.0]
    exact, g = evaluate(p, a, b, np.repeat(times[:, None], n, 1), k)
    grid = ScalarGrid(n, a, b, times, k)
    base, initial, total = grid.solve(p)
    np.testing.assert_allclose(total, exact, rtol=0, atol=1e-12)
    np.testing.assert_allclose(base, exact[:, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(initial, g[:, 0], rtol=0, atol=1e-12)
    order = rng.permutation(n)
    v, h, y = grid.solve(p[:, np.r_[order, n]])
    np.testing.assert_allclose(v, base, rtol=0, atol=1e-12)
    np.testing.assert_allclose(h, initial[:, order], rtol=0, atol=1e-12)
    np.testing.assert_allclose(y, total, rtol=0, atol=1e-12)
    law = grid.constraints(p)
    price = crossing(p, a, b, k)
    lo, hi = law.limits()
    np.testing.assert_allclose(np.clip(price, lo, hi), price, rtol=0, atol=1e-12)
    np.testing.assert_allclose(law.total, price.sum(1), rtol=0, atol=1e-12)
    pred = Drawing(rng.random((len(p), n, n)) * p[:, :-1, None])
    answer = law.solve(pred.integral())
    assert np.max(((price - answer) ** 2 - (price - pred.integral()) ** 2).sum(1)) <= 1e-12
    for constant in (False, True):
        new = law.complete(pred, constant)
        np.testing.assert_allclose(new.integral(), answer, rtol=0, atol=1e-12)
        np.testing.assert_allclose(new.gradient([0])[:, 0], initial, rtol=0, atol=1e-12)
        assert np.min(new.rates) >= -1e-13 and np.max(new.rates - law.cap[:, :, None]) <= 1e-12


@pytest.mark.parametrize("seed", range(80))
def test_box_shift(seed):
    rng = np.random.default_rng(seed)
    shape = (4, 9, 1 + seed % 40)
    v = rng.normal(size=shape)
    lo = rng.uniform(-1, 1, size=shape)
    hi = lo + rng.random(shape)
    hi[:, 0, :] = lo[:, 0, :]
    point = rng.uniform(lo, hi)
    point[:, 1] = hi[:, 1]
    point[:, 2] = lo[:, 2]
    total = point.sum(-1)
    result = project(v, lo, hi, total)
    np.testing.assert_allclose(result.sum(-1), total, atol=2e-13, rtol=0)
    # A slow independent bisection of the multiplier.
    a, b = np.full(total.shape, -20.0), np.full(total.shape, 20.0)
    for _ in range(70):
        t = (a + b) / 2
        y = np.clip(v + t[..., None], lo, hi)
        over = y.sum(-1) > total
        a[~over] = t[~over]
        b[over] = t[over]
    np.testing.assert_allclose(result, y, atol=2e-13, rtol=0)
    assert np.all(((v - result) * (point - result)).sum(-1) < 1e-12)


@pytest.mark.parametrize("seed", range(23))
def test_path_projections(seed):
    rng = np.random.default_rng(seed)
    m = 7
    cap = rng.random((4, m))
    actual = Drawing(rng.random((4, m, m)) * cap[:, :, None])
    proposal = Drawing(rng.random((4, m, m)) * cap[:, :, None])
    before = np.inf
    for n in (1, 2, 4, 8):
        t = positions(n)
        total = actual.trajectory(t).sum(-1)
        result = refine(proposal, total, cap)
        for method in ("signed", "legal"):
            g, h = result.read(t, method)
            np.testing.assert_allclose(h.sum(-1), total, atol=1e-12, rtol=0)
            if method == "legal":
                assert np.all(g >= 0) and np.all(g <= cap[:, None, :])
        u, w = gauss(m)
        pts = (np.arange(n)[:, None] + u[None, :]).ravel() / n
        weights = np.tile(w, n) / n
        true = actual.gradient(pts)

        def loss(g, true=true, weights=weights):
            return ((g - true) ** 2 * weights[None, :, None]).sum()

        original = loss(proposal.gradient(pts))
        signed = loss(result.read(pts)[0])
        assert abs(original - signed - (result.change**2).sum() * m / n) < 1e-11
        assert signed <= before + 1e-12
        before = signed
        assert loss(result.read(pts, "legal")[0]) <= loss(result.read(pts, "mean")[0]) + 1e-12


def test_adverse_per_coordinate_and_order():
    # Clipping the high second value redirects the remaining surplus away
    # from a correct first value. Total squared error still falls.
    amount = [0.6, 1.2, 0.0]
    target = np.array([0.6, 0.2, 0.4])
    fixed = project(amount, 0, [1.0, 0.4, 1.0], 1.2)
    assert abs(fixed[0] - target[0]) > 0.05
    assert np.linalg.norm(fixed - target) < np.linalg.norm(amount - target)
    # Even ordering can worsen. The optimum under the box is not the ground truth.
    raw = np.array([0.52, 0.10, 0.56])
    truth = np.array([0.3, 0.25, 0.45])
    fitted = project(raw, 0, [1.0, 1.0, 0.45], 1.0)
    assert raw.argmax() == truth.argmax()
    assert fitted.argmax() != truth.argmax()
    assert np.linalg.norm(fitted - truth) < np.linalg.norm(raw - truth)


def test_same_law_and_half_probabilities():
    # A real transform sampling at -1 could divide by zero.
    p = np.full((2, 33), 1 / 33)
    for a, b in [([0.5, 0.5], [1.0, 0]), ([0.0, 1.0], [1.0, 0]), ([1.0], [1.0])]:
        grid = ScalarGrid(32, a, b, [0, 0.5, 1])
        v, h, x = grid.solve(p)
        ref, g = evaluate(p, a, b, np.repeat(np.array([[0.0], [0.5], [1.0]]), 32, 1))
        np.testing.assert_allclose(h, g[:, 0], rtol=0, atol=2e-12)
        np.testing.assert_allclose(x, ref, rtol=0, atol=2e-12)
        np.testing.assert_allclose(v, x[:, 0], rtol=0, atol=2e-12)
        if a == b:
            assert np.max(abs(x - v[:, None])) < 1e-12


@pytest.mark.parametrize(
    "a,b,t,n",
    [
        ([1], [1], [], 3),
        ([1], [1], [-1], 1),
        ([1], [1, 0], [1], 3),
        ([1], [np.inf], [1], 3),
        ([1], [1], [2], 4),
        ([-0.5, 1.5], [1, 0], [1], 3),
        ([1], [1], [1], 0),
        ([1], [1], [1], 65),
    ],
)
def test_bad_inputs(a, b, t, n):
    with pytest.raises(ValueError):
        ScalarGrid(n, a, b, t)


def test_bad_projections():
    for values in [
        ([1.0], 0, 1, 1.5),
        ([0.0, 0.0], 1, 0.5, 1.0),
        ([np.nan], 0, 1, 0.5),
        ([], 0, 1, 0),
    ]:
        with pytest.raises(ValueError):
            project(*values)
    for vals in [[0.1, 0.4, 0.6], [0.1, -0.1], [float("nan"), 1.0]]:
        with pytest.raises(ValueError):
            ScalarGrid(len(vals) - 1, [1], [1]).solve([vals])
