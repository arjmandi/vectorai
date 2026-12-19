"""Compare interval primitives with exact rationals and independent decimal arithmetic."""

from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction
from itertools import product

import numpy as np
import pytest
import torch
from int_interval import (
    LIMIT,
    SAT,
    Box,
    E,
    J,
    S,
    attend,
    dot,
    expneg,
    mul,
    point,
    ratio,
    scale,
    softmax,
)
from int_tube import Tube, distance, residual
from test_reach import fixture
from test_relation import inputs


def test_table_edges():
    rng = np.random.default_rng(152)
    z = np.r_[0, 1, J - 1, J, J + 1, SAT - 1, SAT, SAT + 1, 100 * S, rng.integers(0, SAT, 400)]
    low, high = expneg(z)
    with localcontext() as ctx:
        ctx.prec = 70
        for n, a, b in zip(z, low, high, strict=True):
            x = (-D(int(n)) / S).exp() * E
            assert int(a) <= x <= int(b)
        for t in (point(z / S), point(-z / S)):
            y = t.tanh()
            for n, a, b in zip(t.l, y.l, y.h, strict=True):
                x = (D(2 * int(n)) / S).exp()
                assert int(a) <= (x - 1) * S / (x + 1) <= int(b)
        s = scale()
        assert int(s.l) < D(7) * S / (10 * D(96).sqrt()) < int(s.h)
    with pytest.raises(ValueError):
        expneg(-1)


def test_log_positions():
    index, x, allowed = distance(562)
    assert np.array_equal(allowed, ~np.eye(len(index), dtype=bool))
    for k in range(len(index)):
        assert int(x.l[0, k]) <= D(1 + k).ln() * S <= int(x.h[0, k])


def test_overflow_guards():
    with pytest.raises(OverflowError):
        mul(np.array([2**32]), np.array([2**32]))
    with pytest.raises(OverflowError):
        dot(np.array([[2**31, 2**31]]), np.array([[2**31], [-(2**31)]]))
    with pytest.raises(OverflowError):
        Box(-LIMIT - 1, 2)
    with pytest.raises(ValueError):
        ratio(0, 1, 0, 1)
    with pytest.raises(ValueError):
        point(float("inf"))


def test_mixed_signs():
    a = Box(np.array([[-3577811, 6211132]]), np.array([[218733, 6488331]]))
    b = Box(np.array([[-185846], [-2123376]]), np.array([[-104], [823461]]))
    c = a @ b
    for p, q, r, s in product(
        *zip(a.l[0], a.h[0], strict=True), *zip(b.l[:, 0], b.h[:, 0], strict=True)
    ):
        ref = Fraction(int(p) * int(r) + int(q) * int(s), S)
        assert int(c.l[0, 0]) <= ref <= int(c.h[0, 0])


def test_masked_attention_corners():
    valid = np.array([[False, True, True]])
    x = Box(np.array([[-3 * S, 0, -S]]), np.array([[5 * S, S, 2 * S]]))
    v = Box(np.array([[-2 * S], [-4 * S], [3 * S]]), np.array([[S], [-2 * S], [5 * S]]))
    bound = attend(x, valid, v)
    prob = softmax(x, valid)
    assert prob.h[0, 0] == 0
    for a, b, c, d in product([0, 1], [-1, 2], [-4, -2], [3, 5]):
        p = D(a).exp() / (D(a).exp() + D(b).exp())
        y = S * (p * c + (1 - p) * d)
        assert int(bound.l[0, 0]) <= y <= int(bound.h[0, 0])
        assert int(prob.l[0, 1]) <= p * S <= int(prob.h[0, 1])


def test_large_ratios():
    # 2^56 weight times 2^28 count exceeds 64-bit arithmetic.
    logits = point(np.array([[0.0, -3.0, 1.0, -40.0]]))
    valid = np.ones((1, 4), bool)
    priors = point([[1.0, 32.0, 0.25, 0.25]])
    w = np.array([0])
    x = [D(1), 32 * D(-3).exp(), D(1).exp() / 4, D(-40).exp() / 4]
    r = residual(logits, valid, w, priors)
    assert D(int(r[0])) >= S * sum(x[1:]) / sum(x)
    assert D(int(r[0])) - S * sum(x[1:]) / sum(x) < 2
    b = residual(logits, valid, w, priors, True)
    assert b[0, 0] == 0
    for j in range(1, 4):
        assert D(int(b[0, j])) >= S * x[j] / (x[0] + x[j])


@pytest.mark.parametrize("partials", [True, False])
def test_box_for_full_target(partials):
    torch.set_num_threads(1)
    f = fixture()
    prior = torch.from_numpy(inputs(19)[0]["prior"])
    tube = Tube(f, prior, components=partials)
    rng = np.random.default_rng(17)
    m = f.valid.numpy().copy()
    i = np.arange(tube.n)
    m[i, tube.winner] = False
    eps = m.astype("i8") * 512 if partials else np.full(tube.n, 2048, dtype="i8")
    initial = f.local.numpy()
    r = tube.target(eps)
    for k in range(8):
        q = m * rng.uniform(size=m.shape)
        if partials:
            q *= eps / S
        else:
            q *= eps[:, None] / S / np.maximum(q.sum(1, keepdims=True), 1)
        q[i, tube.winner] = 1 - q.sum(1)
        actual = f.target(torch.tensor(q)).numpy()

        def measure(z):
            return z * m if partials else (z * m).sum(1)

        assert np.all(measure(actual) * S <= r + 1e-8), k
        assert np.all(measure(initial) * S <= tube.initial + 1e-8)
    with pytest.raises(ValueError):
        tube.target(np.full_like(eps, S // 2))


def test_fail_closed_on_invalid_proposals():
    from types import SimpleNamespace

    from int_check import verify_region

    caps = np.array([80, 90], dtype="i8")
    tube = SimpleNamespace(initial=caps.copy(), target=lambda e: e.copy())
    got = verify_region(tube, caps)
    assert got["minimum_gap"] == S - 180 and got["at_limit"] == 2
    for bad in (caps - 1, caps + S // 2, caps.astype(float), caps[:1]):
        with pytest.raises(ValueError):
            verify_region(tube, bad)
    tube.target = lambda e: e + 1
    with pytest.raises(ValueError, match="invariant"):
        verify_region(tube, caps)
