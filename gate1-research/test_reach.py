"""Extremal and random checks of each inequality used in the reachability audit."""

from itertools import product

import numpy as np
import pytest
import torch
from angular_wire import read, write
from reach_attention import AtPosition, grouped_dot, ratio
from reach_box import Reach, probability_box, retain, transform
from relation_attention import WIDTH, Context, geometry
from relation_law import Flow
from test_relation import inputs


def test_ratio_corners():
    rng = np.random.default_rng(42)
    for n in (1, 3, 7):
        a, b = rng.uniform(size=(2, 16, n))
        low, high = np.minimum(a, b), np.maximum(a, b)
        low[:3] = 0.0
        v = rng.normal(size=low.shape)
        if n > 1:
            low[:4, -1] = high[:4, -1] = 0.0
        exact = np.full(len(v), -np.inf)
        for corner in product((False, True), repeat=n):
            w = np.where(corner, high, low)
            keep = w.sum(1) > 0
            exact[keep] = np.maximum(exact[keep], (v[keep] * w[keep]).sum(1) / w[keep].sum(1))
        np.testing.assert_allclose(ratio(v, low, high), exact, atol=2e-14)
    with pytest.raises(ValueError):
        ratio(v, high, low)


def test_grouped_dot():
    rng = np.random.default_rng(98)
    sizes = [1, 4, 3, 1, 7]
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    x, y = rng.normal(size=(2, sum(sizes), 13))
    lo, hi = grouped_dot(x, y, starts, tile=2)
    for i, (a, n) in enumerate(zip(starts, sizes, strict=True)):
        for j, (b, m) in enumerate(zip(starts, sizes, strict=True)):
            mat = x[a : a + n] @ y[b : b + m].T
            np.testing.assert_allclose([lo[i, j], hi[i, j]], [mat.min(), mat.max()])


def test_cap_trimming():
    probs = np.array([[0.80, 0.199, 0.001, 0.0], [0.999, 0.001, 0.0, 0.0]])
    winner = probs.argmax(1)
    valid = probs > 0.0
    r, c = np.where(valid & (np.arange(4)[None, :] != winner[:, None]))
    for gaps in (np.array([6.0, 8.0, 12.0]), np.array([8.0, -900.0, 1000.0])):
        low, high = probability_box(probs, valid, winner, r, c, gaps)
        assert np.all(low <= probs) and np.all(probs <= high)
        keep, d = retain(high, winner, 0.005)
        assert np.all(d <= 0.005) and not keep[~valid].any()
        assert keep[0, 0] and keep[1, 0]


def fixture():
    torch.manual_seed(4263)
    p, g, x = inputs(19)
    g[:4] = 13
    w, _ = write(
        p, g, x, 79, level=1, gain=12, slope=24.0, profile="active", shift=384, divisor=128
    )
    model = Context().double().eval()
    model.requires_grad_(False)
    f = torch.randn(int(p["groups"].max()) + 1, WIDTH, dtype=torch.float64)
    f[0] = 0
    return Flow(read(w, p), p, (model, f, torch.from_numpy(p["prior"])), dtype=torch.float64)


def test_query_key_endpoints():
    net = fixture()
    q, k = transform(net)
    x = net.states(net.local).numpy()
    joins = np.concatenate([x, net.center.numpy()], 1)
    with torch.inference_mode():
        actual_q = net.net.query(torch.from_numpy(joins)).numpy() / 4.0
        actual_k = net.net.key(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(
        actual_q, np.einsum("ni,nij->nj", net.local.numpy(), q), atol=1.0e-12
    )
    np.testing.assert_allclose(
        actual_k, np.einsum("ni,nij->nj", net.local.numpy(), k), atol=1.0e-12
    )
    assert net.graph[0].shape == geometry(19)[0].shape


def test_support_encloses_trajectory():
    f = fixture()
    box = Reach(f)
    base = box.gap.copy()
    box.step_counts()
    box.step_trim()
    envelope = AtPosition(box, 0.15)
    envelope.refine(4.0)
    assert np.all(box.gap >= base)
    rng = np.random.default_rng(21)
    directions = rng.normal(size=(len(box.ii), 64))
    cap = envelope.support(directions, box.ii)
    with torch.inference_mode():
        for depth in (0.0, 0.2, 1.0, 3.0, 5.0):
            q = f.integrate(steps=24, depth=depth)
            assert np.all(q.numpy() >= box.low - 1.0e-9) and np.all(q.numpy() <= box.high + 1.0e-9)
            x = f.states(q).unsqueeze(0)
            a, v = f.net.weights(x, f.center.unsqueeze(0), x, f.graph)
            weighted = (a @ v).transpose(1, 2).reshape(len(q), -1).numpy()
            assert np.all((directions * weighted).sum(1) <= cap + 1.0e-8)
            picked = box.passes()
            np.testing.assert_array_equal(q.numpy().argmax(1)[picked], box.winner[picked])
            logits = f.like + f.prior(q).clamp_min(1.0e-30).log() + f.weight * f.message(q)
            actual = logits[box.rows, box.wins] - logits[box.rows, box.cols]
            assert np.all(actual.numpy() >= box.gap - 1.0e-8)
