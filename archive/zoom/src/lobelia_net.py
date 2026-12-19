"""A matched English reader. Only the training graph has access to marked positions."""

from hashlib import sha256

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from .data import CACHE
from .edelweiss_device import stream
from .entailment import Entailment
from .guten import check
from .lobelia import BACKBONE, eligibility, marks
from .myrtle import SEED
from .myrtle_net import Reader, attend, losses
from .net import weights

ARMS = ("ordinary", "grouped", "exchange", "localized", "moved")


class English(Entailment):
    """Same relative-position geometry, English vocabulary and new parameters."""

    def __init__(self, dtype=mx.float16):
        self.name = "lobelia"
        self.dtype = dtype
        self.eps = 1.0e-7
        self.h = 12
        self.d = 64
        self.pad = 0
        self.layers = 12
        self.rel = np.load(CACHE / "nli" / "buckets.npy").astype("i4")
        check(self.rel.shape == (1023,) and np.all(self.rel == -self.rel[::-1]))
        self.w = w = {k.removeprefix("deberta."): v for k, v in weights(BACKBONE, dtype).items()}
        check(w["embeddings.word_embeddings.weight"].shape == (128100, 768))
        self.rel_proj = []
        self.indices = {}
        rel = self.norm(w["encoder.rel_embeddings.weight"], "encoder.LayerNorm")
        for i in range(self.layers):
            p = f"encoder.layer.{i}.attention.self."
            for suffix in [".weight", ".bias"]:
                w[p + "qkv" + suffix] = mx.concatenate(
                    [w.pop(p + s + "_proj" + suffix) for s in ("query", "key", "value")], axis=0
                )
            z = (
                self.linear(rel, p + "qkv")[:, :1536]
                .reshape(512, 2, self.h, self.d)
                .transpose(1, 2, 3, 0)
            )
            self.rel_proj.append(mx.contiguous(z))
        mx.eval(w, self.rel_proj)


def shared(module, x):
    """One draw of dropout per version, shared among the five classifier outputs."""
    w = module.down.astype(x.dtype)
    u = module.up.astype(x.dtype)
    noise = module.drop(mx.ones((len(x), 1, w.shape[-1]), dtype=x.dtype))
    return ((x @ w) * noise) @ (2 * u)


class Local(Reader):
    def __init__(self):
        super().__init__(English())

    # Keep Reader.__call__ unchanged and strictly independent for inference.
    def training_views(self, ids, mask, mark):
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
            last = j == net.layers - 1
            if last:
                x = x[:, :1]
                q = q[:, :, :1]
                qpos, kpos = qpos[:, :, :1], kpos[:, :, :, :1]
                # Per copy change the support of the same last attention query.
                valid = mx.concatenate([valid, valid & ~mark[:, None, :, :]], axis=2)
            y = attend(q, k, v, key, query, qpos, kpos, valid)
            y = y.transpose(0, 2, 1, 3).reshape(batch, 5 if last else x.shape[1], 768)
            out = net.linear(y, layer + "attention.output.dense")
            if d is not None:
                out = out + (shared(d.attention, y) if last else d.attention(y))
            x = net.norm(x + out, layer + "attention.output.LayerNorm")
            z = nn.gelu(net.linear(x, layer + "intermediate.dense"))
            out = net.linear(z, layer + "output.dense")
            if d is not None:
                out = out + (shared(d.output, z) if last else d.output(z))
            x = net.norm(x + out, layer + "output.LayerNorm")
        h = nn.gelu(net.linear(x, "pooler.dense") + shared(self.pooler, x))
        y = net.linear(h, "classifier").astype(mx.float32)
        return y[:, :, mx.array([0, 2, 1])] + h.astype(mx.float32) @ self.logit_delta + self.bias


def margins(scores, one):
    # Version i, mark corresponding to paired version j. A common class bias cancels.
    x = scores.reshape(-1, 4, 4, 3)
    v = one.reshape(-1, 4, 3).astype(mx.float32)
    difference = (x * (v[:, :, None, :] - v[:, None, :, :])).sum(-1)
    return 0.5 * (difference + difference.swapaxes(-1, -2))


def risks(scores, y, pairs):
    z = scores[:, 0]
    one = mx.arange(3)[None, :] == y[:, None]
    original = losses(z, y, mx.arange(len(y)))[:2]
    base = margins(mx.broadcast_to(z[:, None, :], (len(z), 4, 3)), one)
    removed = margins(scores[:, 1:], one)

    def average(x):
        return (pairs * mx.logaddexp(x, mx.zeros_like(x))).sum() / mx.maximum(1, pairs.sum())

    return mx.concatenate([original, mx.stack([average(-base), average(removed - base)])])


def criterion(model, x, y, mask, valid, arm):
    scores = model.training_views(*x, mask)
    ce, group, swap, local = risks(scores, y, valid)
    if arm == "ordinary":
        return ce
    if arm == "grouped":
        return group
    return group + 0.5 * swap + (0 if arm == "exchange" else 0.5 * local)


def prepare(p, job, arm):
    check(arm in ARMS)
    ix, y, _ = job
    x = p.inputs(ix)
    m, shift = marks(x[0])
    valid = eligibility(y, m)
    return (
        tuple(mx.array(t) for t in x),
        mx.array(y),
        mx.array(shift if arm == "moved" else m),
        mx.array(valid),
        arm,
    )


def start():
    mx.random.seed(SEED)
    mx.set_cache_limit(160 * 1024**2)
    model = Local()
    mx.eval(model.parameters())
    initial = sha256()
    count = 0
    for k, v in sorted(tree_flatten(model.parameters())):
        initial.update(k.encode())
        initial.update(np.asarray(v).tobytes())
        count += v.size
    check(count == 1108227)
    return model, initial.hexdigest(), count


def infer(model, p, seed=None):
    model.eval()
    out = np.full((len(p.length), 3), np.nan, "f")
    seen = np.zeros(len(out), bool)
    padded = 0
    shape = (p.length + 7) // 8 * 8
    for ix, slots in stream(shape, np.ones(len(out), bool), seed):
        ids, mask = p.inputs(ix)
        check(len(ix) == 16 and (shape[ix] == ids.shape[1]).all())
        z = np.asarray(model(mx.array(ids), mx.array(mask)))
        ids_ = ix[slots]
        check(not seen[ids_].any())
        out[ids_] = z[slots]
        seen[ids_] = True
        padded += ids.size
    check(seen.all() and np.isfinite(out).all())
    return out[p.lookup], padded
