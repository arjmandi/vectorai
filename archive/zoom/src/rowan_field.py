"""Exact derivatives of the smooth evidence with respect to attention-key gates."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .rowan import TEMP, check
from .split import embed, layers


def apply(net, x, visible, gate):
    """Expose the head weights for differentiation and for the matched comparator."""
    n, m, d = x.shape
    valid = visible[:, None, :, None]
    allowed = visible[:, None, None, :]
    terms = []
    for j in range(net.layers):
        prefix = f"encoder.layer.{j}."
        combined = net.linear(x, prefix + "attention.self.qkv")
        q, k, v = [
            a.reshape(n, m, net.h, net.d).transpose(0, 2, 1, 3)
            for a in mx.split(combined, 3, axis=-1)
        ]
        h = (q @ k.swapaxes(-1, -2)) * (net.d**-0.5)
        score = mx.where(allowed, h + gate[:, j, None, None, :].astype(h.dtype), -1.0e4)
        weight = mx.softmax(score, axis=-1, precise=True)
        terms.append(
            mx.stop_gradient(mx.sum(mx.where(valid, weight, 0.0).astype(mx.float32), axis=(1, 2)))
        )
        att = (weight @ v).transpose(0, 2, 1, 3).reshape(n, m, d)
        y = net.linear(att, prefix + "attention.output.dense")
        x = net.norm(x + y, prefix + "attention.output.LayerNorm")
        z = net.linear(
            nn.gelu(net.linear(x, prefix + "intermediate.dense")), prefix + "output.dense"
        )
        x = net.norm(x + z, prefix + "output.LayerNorm")
    return net.linear(x, "qa_outputs").astype(mx.float32), mx.stack(terms, axis=1).sum(1)


def evidence(y, doc):
    scores = mx.where(doc[:, :, None], y / TEMP, -1.0e4)
    return (TEMP * mx.logsumexp(scores, axis=1) - 0.5 * y[:, 0]).sum(1)


def reference(net, pack, gate=None, gradient=True):
    ids = mx.array(pack.ids)
    typ = mx.array(pack.types)
    doc = mx.array(pack.doc)
    live = mx.array(pack.valid)
    x = embed(net, ids, typ, mx.arange(ids.shape[1]))
    shape = (len(ids), net.layers, ids.shape[1])
    if gate is None:
        gate = mx.zeros(shape, mx.float32)
    else:
        check(gate.shape == shape and np.isfinite(gate).all())
        gate = mx.array(gate.astype("f"))
    scale = 64.0 if net.dtype == mx.float16 else 1.0

    def objective(u):
        y, attention = apply(net, x, live, u)
        s = evidence(y, doc)
        return s.sum() * scale, (s, y, attention)

    if gradient:
        (_, parts), g = mx.value_and_grad(objective)(gate)
        out = (*parts, g / scale)
    else:
        out = objective(gate)[1]
    mx.eval(*out)
    return tuple(np.asarray(z) for z in out)


def full(net, pack, key):
    """Apply one constant log weight to each key across the twelve layers."""
    check(key.shape == pack.ids.shape and np.isfinite(key).all())
    ids = mx.array(pack.ids)
    h = embed(net, ids, mx.array(pack.types), mx.arange(ids.shape[1]))
    mask = mx.array(np.where(pack.valid, key, -1.0e4).astype("f")).astype(net.dtype)[
        :, None, None, :
    ]
    for j in range(net.layers):
        p = f"encoder.layer.{j}."
        qkv = net.linear(h, p + "attention.self.qkv")
        a = net.linear(net.att(qkv, mask), p + "attention.output.dense")
        h = net.norm(h + a, p + "attention.output.LayerNorm")
        z = net.linear(nn.gelu(net.linear(h, p + "intermediate.dense")), p + "output.dense")
        h = net.norm(h + z, p + "output.LayerNorm")
    return np.array(net.linear(h, "qa_outputs").astype(mx.float32))


def shortened(net, pack, keep):
    index, valid = pack.rows(keep)
    x = mx.array(np.take_along_axis(pack.ids, index, axis=1))
    types = mx.array(np.take_along_axis(pack.types, index, axis=1))
    h = embed(net, x, types, mx.array(index))
    h = layers(net, h, mx.array(valid), 0, net.layers)
    y = np.array(net.linear(h, "qa_outputs").astype(mx.float32))
    out = np.zeros((*pack.ids.shape, 2), dtype="f")
    i, j = np.nonzero(valid)
    out[i, index[i, j]] = y[i, j]
    return out
