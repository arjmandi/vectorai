"""MLX inference for the released multilingual mDeBERTa XNLI model."""


import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .beam import Beam
from .net import CACHE, weights

ROOT = CACHE / "nli"


class Entailment(Beam):
    def __init__(self, dtype=mx.float16):
        self.name = "nli"
        self.dtype = dtype
        self.eps = 1.0e-7
        self.h = 12
        self.d = 64
        self.pad = 0
        self.layers = 12
        self.rel = np.load(ROOT / "buckets.npy").astype("i4")
        assert self.rel.shape == (1023,) and np.all(self.rel == -self.rel[::-1])
        self.w = w = {s.removeprefix("deberta."): v for s, v in weights(ROOT, dtype).items()}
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

    def state(self, ids, visible):
        batch, n = ids.shape
        qpos, kpos, m = self.positions(n)
        mask = visible[:, None, None, :]
        x = self.norm(self.w["embeddings.word_embeddings.weight"][ids], "embeddings.LayerNorm")
        x = x * visible[:, :, None]
        factor = (3 * self.d) ** -0.5
        for i in range(self.layers):
            p = f"encoder.layer.{i}."
            qkv = self.linear(x, p + "attention.self.qkv")
            q, k, v = [
                u.reshape(batch, n, self.h, self.d).transpose(0, 2, 1, 3)
                for u in mx.split(qkv, 3, axis=-1)
            ]
            rel = self.rel_proj[i][:, :, :, 256 - m : 256 + m]
            qk = mx.take_along_axis(q @ rel[1], qpos, axis=-1)
            kq = mx.take_along_axis(k @ rel[0], kpos, axis=-1)
            bias = (qk + kq.swapaxes(-1, -2)) * factor
            scores = mx.where(mask, bias, -float("inf"))
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=factor, mask=scores)
            y = y.transpose(0, 2, 1, 3).reshape(batch, n, 768)
            # The final output classifier only depends on the first token of the last layer.
            if i == self.layers - 1:
                x = x[:, :1]
                y = y[:, :1]
            y = self.linear(y, p + "attention.output.dense")
            x = self.norm(x + y, p + "attention.output.LayerNorm")
            z = self.linear(nn.gelu(self.linear(x, p + "intermediate.dense")), p + "output.dense")
            x = self.norm(x + z, p + "output.LayerNorm")
        return x[:, 0]

    def logits(self, ids, mask):
        h = self.state(mx.array(ids), mx.array(mask))
        y = nn.gelu(self.linear(h, "pooler.dense"))
        return np.asarray(self.linear(y, "classifier").astype(mx.float32))

    def run(self, arrays, batch=24):
        lengths = np.fromiter(map(len, arrays), int, count=len(arrays))
        if not len(lengths):
            return np.zeros((0, 3), "f")
        if not (1 <= min(lengths) and max(lengths) <= 512 and batch >= 1):
            raise ValueError("Invalid NLI batch")
        idx = np.argsort(lengths, kind="stable")
        out = np.zeros((len(arrays), 3), "f")
        for a in range(0, len(idx), batch):
            sel = idx[a : a + batch]
            w = (lengths[sel[-1]] + 7) // 8 * 8
            ids = np.zeros((len(sel), w), "i")
            for j, i in enumerate(sel):
                ids[j, : lengths[i]] = arrays[i]
            out[sel] = self.logits(ids, np.arange(w) < lengths[sel, None])
        if not np.isfinite(out).all():
            raise ArithmeticError("Nonfinite NLI output")
        return out
