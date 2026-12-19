"""Condition low-rank residuals on the active state and static gap observations."""

from hashlib import sha256

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from .linden import CHANNELS, MODES, NARROW, SEED, checkpoint
from .net import Net
from .pine_reader import loss, restore, update_keys
from .poplar_device import send
from .rowan import check
from .split import embed, layers
from .sumac_data import table
from .tulip import digest

D = 384
PREFIX = "linden."
MIXED = mx.float16


def fingerprint(state):
    h = sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(np.asarray(v).tobytes())
    return h.hexdigest()


def initial(mode, dtype=MIXED):
    check(mode in MODES)
    net = Net("reader")
    restore(net, False)
    net.dtype = dtype
    net.w = {k: v.astype(dtype) for k, v in net.w.items()}
    active = {k: v.astype(mx.float32) for k, v in update_keys(net.w).items()}
    rng = np.random.default_rng(SEED)
    if mode != "none":
        for tag in ("first", "last"):
            name = PREFIX + tag + "."
            for part, n in (("codes", CHANNELS * 3 + 2), ("gate", D)):
                mat = rng.standard_normal((n, NARROW)) / np.sqrt(n)
                active[name + part] = mx.array(mat.astype("f"))
            active[name + "out"] = mx.zeros((NARROW, D), mx.float32)
    mx.eval(net.w, active)
    return net, active


def assign(net, weights):
    net.w.update({k: v.astype(net.dtype) for k, v in weights.items()})


def restore_fit(mode):
    rows = table("linden_fit_" + mode)
    row = min(rows, key=lambda x: float(x["valid"]))
    f = checkpoint(mode)
    check(int(row["improved"]) == 1 and digest(f) == row["sha"])
    net, state = initial(mode)
    w = mx.load(str(f))
    check(
        set(state) == set(w)
        and all(t.shape == w[k].shape and w[k].dtype == MIXED for k, t in state.items())
    )
    assign(net, w)
    mx.eval(net.w)
    return net, row


def normalize(x):
    return mx.fast.layer_norm(x, None, None, 1e-5)


def residual(weights, x, codes, tag):
    name = PREFIX + tag + "."
    u = codes[..., :-2].reshape(*x.shape[:-1], 3, CHANNELS)
    c = normalize(u).reshape(*x.shape[:-1], 3 * CHANNELS)
    t = mx.concatenate((c, mx.log1p(codes[..., -2:])), axis=-1).astype(x.dtype)
    feat = nn.gelu(t @ weights[name + "codes"])
    gate = mx.sigmoid(normalize(x) @ weights[name + "gate"])
    return (feat * gate) @ weights[name + "out"]


def infer(net, ids, types, position, first, gather, final, live, *signals):
    check(len(signals) in (0, 2))
    x = embed(net, ids, types, mx.arange(ids.shape[1]))
    x = send(net, x, live, position, 0)
    if signals:
        x = x + residual(net.w, x, signals[0], "first")
    x = layers(net, x, first, 1, 6)
    x = send(net, x, first, gather, 6)
    if signals:
        x = x + residual(net.w, x, signals[1], "last")
    x = layers(net, x, final, 7, 12)
    return net.linear(x, "qa_outputs").astype(mx.float32)


def inputs(pack, path, signals):
    return tuple(
        map(
            mx.array,
            (
                pack.ids,
                pack.types,
                path.early,
                path.first,
                path.gather,
                path.final,
                pack.valid,
                *signals,
            ),
        )
    )


def rate(step, n):
    check(0 <= step < n and n > 1)
    return min(1.0, (step + 1) / 96.0) * (1 - 0.875 * step / (n - 1))


class Trainer:
    def __init__(self, mode, n):
        self.mode = mode
        self.n = n
        self.net, self.state = initial(mode)
        self.groups = [
            (
                [k for k in self.state if k.startswith(PREFIX) == new],
                optim.AdamW(learning_rate=peak, weight_decay=0.01, bias_correction=True),
                peak,
            )
            for new, peak in [(False, 1.0e-5), (True, 1.0e-3)]
            if not new or mode != "none"
        ]
        self.scale = 16.0

        def objective(state, x, y):
            assign(self.net, state)
            return self.scale * loss(infer(self.net, *x), *y)

        self.grad = mx.value_and_grad(objective)

    def update(self, step, x, y, receipt=False):
        val, grads = self.grad(self.state, x, y)
        small, norm = optim.clip_grad_norm({k: v / self.scale for k, v in grads.items()}, 1.0)
        current = {}
        for keys, opt, base in self.groups:
            opt.learning_rate = rate(step, self.n) * base
            add = opt.apply_gradients({k: small[k] for k in keys}, {k: self.state[k] for k in keys})
            current.update(add)
        check(set(current) == set(self.state))
        self.state = current
        mx.eval(self.state, val, norm, *[g.state for _, g, _ in self.groups])
        a, b = float(val.item()) / self.scale, float(norm.item())
        check(np.isfinite(a + b))
        if receipt:
            return a, b, fingerprint(grads), fingerprint(current)
        return a, b
