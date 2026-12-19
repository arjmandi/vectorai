"""Independent premise/question attention. Grouping lives in the training loss."""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .entailment import Entailment
from .guten import check
from .myrtle import batches
from .myrtle_bucket import gather
from .myrtle_data import MODE


class Adapter(nn.Module):
    def __init__(self, width=768, rank=16):
        super().__init__()
        self.down = mx.random.normal((width, rank)) / math.sqrt(width)
        self.up = mx.zeros((rank, 768))
        self.drop = nn.Dropout(0.05)

    def __call__(self, x):
        down = self.down.astype(x.dtype)
        up = self.up.astype(x.dtype)
        return self.drop(x @ down) @ (2 * up)


class Delta(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = Adapter()
        self.v = Adapter()
        self.attention = Adapter()
        self.output = Adapter(3072)


def attend(q, k, v, rel_k, rel_q, qpos, kpos, valid):
    scale = (3 * q.shape[-1]) ** (-0.5)
    # The final classifier needs one query. Do not construct unused half-precision
    # scores whose unscaled dot products can overflow and corrupt backward passes.
    q = q * scale
    qk = gather(q @ rel_k, qpos)
    kq = gather((scale * k) @ rel_q, kpos)
    scores = (q @ k.swapaxes(-1, -2)) + (qk + kq.swapaxes(-1, -2))
    p = mx.softmax(mx.where(valid, scores, -float("inf")), axis=-1, precise=True)
    return p @ v


class Reader(nn.Module):
    def __init__(self, backbone=None):
        super().__init__()
        self.base = Entailment() if backbone is None else backbone
        self.delta = [Delta() for _ in range(8)]
        self.pooler = Adapter()
        self.logit_delta = mx.zeros((768, 3))
        self.bias = mx.zeros(3)

    def __call__(self, ids, mask):
        net = self.base
        batch, n = ids.shape
        qpos, kpos, m = net.positions(n)
        valid = mask[:, None, None, :]
        x = net.norm(net.w["embeddings.word_embeddings.weight"][ids], "embeddings.LayerNorm")
        x = x * mask[:, :, None]
        rel = net.norm(net.w["encoder.rel_embeddings.weight"], "encoder.LayerNorm")
        segment = rel[256 - m : 256 + m]
        for j in range(net.layers):
            layer = f"encoder.layer.{j}."
            d = None if j < 4 else self.delta[j - 4]
            q, k, v = mx.split(net.linear(x, layer + "attention.self.qkv"), 3, axis=-1)
            key = net.rel_proj[j][1, :, :, 256 - m : 256 + m]
            query = net.rel_proj[j][0, :, :, 256 - m : 256 + m]
            if d is not None:
                q = q + d.q(x)
                v = v + d.v(x)
                query = query + d.q(segment).reshape(2 * m, 12, 64).transpose(1, 2, 0)
            q, k, v = [w.reshape(batch, n, 12, 64).transpose(0, 2, 1, 3) for w in (q, k, v)]
            if j == net.layers - 1:
                x = x[:, :1]
                q = q[:, :, :1]
                qpos, kpos = qpos[:, :, :1], kpos[:, :, :, :1]
            y = attend(q, k, v, key, query, qpos, kpos, valid)
            y = y.transpose(0, 2, 1, 3).reshape(batch, x.shape[1], 768)
            out = net.linear(y, layer + "attention.output.dense")
            if d is not None:
                out = out + d.attention(y)
            x = net.norm(x + out, layer + "attention.output.LayerNorm")
            z = nn.gelu(net.linear(x, layer + "intermediate.dense"))
            out = net.linear(z, layer + "output.dense")
            if d is not None:
                out = out + d.output(z)
            x = net.norm(x + out, layer + "output.LayerNorm")
        h = nn.gelu(net.linear(x[:, 0], "pooler.dense") + self.pooler(x[:, 0]))
        y = net.linear(h, "classifier").astype(mx.float32)
        return y[:, mx.array([0, 2, 1])] + h.astype(mx.float32) @ self.logit_delta + self.bias


def losses(logits, y, perm):
    """Mean CE, worst-margin group surrogate, matched reallocation of label/prediction pairs."""
    valid = y >= 0
    actual = mx.arange(3)[None, :] == y[:, None]
    target = (actual * logits).sum(1, keepdims=True)
    wrong = mx.where(valid[:, None] & ~actual, logits - target, -float("inf"))

    def cost(w):
        return mx.logsumexp(mx.concatenate([w, mx.zeros((len(w), 1))], axis=1), axis=1)

    ce = cost(wrong).sum() / valid.sum()
    grouped = cost(wrong.reshape(-1, 12)).mean()
    shuffled = cost(wrong[perm].reshape(-1, 12)).mean()
    return mx.stack([ce, grouped, shuffled])


def objective(model, x, y, perm, mode):
    return losses(model(*x), y, perm)[MODE.index(mode)]


def infer(model, p, batch=16):
    model.eval()
    out = np.full((len(p.length), 3), np.nan, "f")
    for ix in batches(p.length, batch):
        ids, mask = p.inputs(ix)
        v = model(mx.array(ids), mx.array(mask))
        out[ix] = np.asarray(v)
    check(np.isfinite(out).all())
    return out[p.lookup]
