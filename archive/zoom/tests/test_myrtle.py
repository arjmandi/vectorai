from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from src.myrtle import choice, rate, schedule
from src.myrtle_net import attend, losses


@pytest.fixture(autouse=True)
def cpu():
    mx.set_cache_limit(160 * 1024**2)
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(old)


def test_schedule_is_balanced_and_shuffling_respects_missing_labels():
    n = 27
    raw = [
        dict(
            PassageID=i,
            QuestionID=i,
            PassageEditID=j,
            sentence2=str(i),
            label="other" if i % 2 == j else "yes",
        )
        for i in range(n)
        for j in range(4)
    ]
    p = SimpleNamespace(
        lookup=np.arange(4 * len(raw)).reshape(-1, 4), length=np.tile([8, 15, 104, 224], len(raw))
    )
    counts = np.zeros_like(p.lookup)
    for jobs, used in schedule(raw, p):
        counts += used
        for ix, y, perm in jobs:
            assert (
                len(ix) % 4 == 0
                and len(ix) <= 16
                and np.array_equal(np.sort(perm), np.arange(len(ix)))
            )
            np.testing.assert_array_equal(y < 0, y[perm] < 0)
    np.testing.assert_array_equal(counts, np.tile([0, 2, 2, 2], (len(raw), 1)))
    assert np.argmax([rate(k, 1000) for k in range(1000)]) == 59
    x = dict(epoch=2, coarse=6, middle=5, fine=4, individual=998)
    assert choice(x) > choice(dict(x, epoch=3))
    assert choice(x) < choice(dict(x, middle=4, fine=6))
    assert choice(x) < choice(dict(x, coarse=5, fine=5))


def test_group_loss_and_gradient():
    rng = np.random.default_rng(998)
    a = rng.normal(size=(12, 3))
    y = np.array([0, 1, -1, 2, -1, 1, 1, 2, 2, 2, 0, 1])
    order = np.arange(len(y))
    order[y >= 0] = rng.permutation(order[y >= 0])

    def explicit(q, mode):
        items = order if mode == 2 else np.arange(len(y))
        groups = items.reshape(-1, 1 if mode == 0 else 4)
        scores = []
        for g in groups:
            miss = [q[i, c] - q[i, y[i]] for i in g if y[i] >= 0 for c in range(3) if c != y[i]]
            if miss:
                scores.append(np.log1p(np.exp(miss).sum()))
        return np.mean(scores)

    for j in range(3):
        v = rng.normal(size=a.shape)

        def f(x, j=j):
            return losses(x, mx.array(y), mx.array(order))[j]

        value, grad = mx.value_and_grad(f)(mx.array(a))
        np.testing.assert_allclose(value, explicit(a, j), atol=1.0e-6)
        np.testing.assert_allclose(
            (np.asarray(grad) * v).sum(),
            (explicit(a + 1.0e-5 * v, j) - explicit(a - 1.0e-5 * v, j)) / 2.0e-5,
            atol=1.0e-5,
        )
        np.testing.assert_array_equal(np.asarray(grad)[y < 0], 0)
        np.testing.assert_allclose(f(mx.array(a + 7)), value, atol=1.0e-6)


def test_relative_attention_and_every_direction():
    rng = np.random.default_rng(223)
    n = 6
    q, k, v = rng.normal(size=(3, 2, 3, n, 4))
    a, b = rng.normal(size=(2, 3, 4, 2 * n))
    r = np.arange(n)
    ik = n + r[:, None] - r[None, :]
    iq = ik.T
    valid = r[None, None, None, :] < np.array([3, 6])[:, None, None, None]
    weight = rng.normal(size=q.shape)

    def slow(args):
        q, k, v, a, b = args
        r = (q @ k.swapaxes(-1, -2)) + np.take_along_axis(q @ a, ik[None, None], axis=-1)
        r += np.take_along_axis(k @ b, iq[None, None], axis=-1).swapaxes(-1, -2)
        p = np.where(valid, np.exp(r / np.sqrt(12)), 0)
        return (p / p.sum(-1, keepdims=True)) @ v

    x = [q, k, v, a, b]

    def fast(t, h):
        return attend(
            t[0][:, :, :h],
            *t[1:],
            mx.array(ik[None, None, :h]),
            mx.array(iq[None, None, :, :h]),
            mx.array(valid),
        )

    for h in (1, n):

        def f(t, h=h):
            return (fast(t, h) * mx.array(weight[:, :, :h])).sum()

        t = list(map(mx.array, x))
        np.testing.assert_allclose(fast(t, h), slow(x)[:, :, :h], atol=1.0e-6)
        grad = mx.grad(f)(t)
        for j, g in enumerate(grad):
            probe = rng.normal(size=g.shape)

            def value(delta, j=j, probe=probe, h=h):
                z = x.copy()
                z[j] = z[j] + probe * delta
                return (slow(z)[:, :, :h] * weight[:, :, :h]).sum()

            np.testing.assert_allclose(
                (np.asarray(g) * probe).sum(),
                (value(1.0e-5) - value(-1.0e-5)) / 2.0e-5,
                atol=8.0e-6,
            )
