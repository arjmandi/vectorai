"""Independent neural passes and question-level losses. Null = token 0."""

import hashlib

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from .almond_fit import ARMS, PARAMETERS, WIDTH, rate
from .caraway_reader import FILES
from .cumin_train import WEIGHTS, read_rows
from .data import CACHE
from .guten import check
from .net import Net
from .split import upper_keys
from .tulip import digest


def initial(dtype):
    check(all(digest(CACHE / "reader" / k) == v for k, v in FILES.items()))
    check(digest(WEIGHTS) == read_rows("adaptation")[0]["sha"])
    net = Net("reader", dtype=dtype)
    state = {
        s.removeprefix("bert."): v.astype(mx.float32) for s, v in mx.load(str(WEIGHTS)).items()
    }
    for j in range(2, 12):
        start = f"encoder.layer.{j}.attention.self."
        for end in (".weight", ".bias"):
            state[start + "qkv" + end] = mx.concatenate(
                [state.pop(start + k + end) for k in ("query", "key", "value")]
            )
    check(set(state) == {k for k in net.w if upper_keys(k, 2)})
    check(all(net.w[k].shape == v.shape for k, v in state.items()))
    check(sum(v.size for v in state.values()) == PARAMETERS)
    net.w.update({k: v.astype(dtype) for k, v in state.items()})
    mx.eval(net.w, state)
    return net, state


def fingerprint(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(np.asarray(v).tobytes())
    return h.hexdigest()


def assign(net, weights):
    net.w.update({k: v.astype(net.dtype) for k, v in weights.items()})


def predict(net, inputs):
    z = net.forward(*inputs).astype(mx.float32)
    return z.reshape(-1, WIDTH, z.shape[1], 2)


def losses(z, local, pool, count):
    b, g, t, h = z.shape
    d = z - z[:, :, :1, :]
    positive = count > 0
    null = mx.zeros_like(d[:, :, :1, :])
    values = mx.where(positive, d, -1.0e8)
    has = mx.any(local, axis=2)
    active = mx.any(positive, axis=2)
    mass = mx.where(active, mx.where(has, 1.0, 0.25), 0.0)
    logz = mx.logsumexp(mx.concatenate([values, null], axis=2), axis=2)
    target = mx.sum(mx.where(local, d, 0.0), axis=2) / mx.maximum(
        1, mx.sum(local, axis=2).astype(mx.float32)
    )
    local_cost = mx.sum((logz - target) * mass, axis=1) / mx.maximum(0.25, mx.sum(mass, axis=1))

    def global_cost(scores, w):
        logsum = mx.logsumexp(
            mx.concatenate([scores.reshape(b, g * t, h), null[:, 0]], axis=1), axis=1
        )
        expected = mx.sum(w * d, axis=(1, 2)) / mx.maximum(1.0, mx.sum(w, axis=(1, 2)))
        return logsum - expected

    shared = global_cost(values, pool.astype(mx.float32))
    multiplicity = mx.maximum(1.0, count)
    address = global_cost(values - mx.log(multiplicity), pool.astype(mx.float32) / multiplicity)
    return mx.stack(
        [local_cost, (local_cost + shared) * 0.5, (local_cost + address) * 0.5], axis=0
    ).mean(axis=2)


class Trainer:
    def __init__(self, mode, n):
        check(mode in ARMS and n > 0)
        self.index = ARMS.index(mode)
        self.n = n
        self.net, self.state = initial(mx.float16)
        self.opt = optim.AdamW(learning_rate=1.5e-5, weight_decay=0.01, bias_correction=True)
        self.scale = 16.0

        def value(state, x, y):
            assign(self.net, state)
            z = predict(self.net, x)
            return self.scale * mx.mean(losses(z, *y)[self.index])

        self.grad = mx.value_and_grad(value)

    def update(self, step, x, y, receipt=False):
        loss, grads = self.grad(self.state, tuple(map(mx.array, x)), tuple(map(mx.array, y)))
        reduced, norm = optim.clip_grad_norm({k: v / self.scale for k, v in grads.items()}, 1.0)
        self.opt.learning_rate = rate(step, self.n)
        self.state = self.opt.apply_gradients(reduced, self.state)
        mx.eval(loss, norm, self.state, self.opt.state)
        val = float(loss.item()) / self.scale
        size = float(norm.item())
        check(np.isfinite(val + size))
        if receipt:
            check(set(grads) == set(self.state))
            return val, size, fingerprint(grads), fingerprint(self.state)
        return val, size
