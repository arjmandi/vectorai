"""DeBERTa-v3-large two-hop passage ranking, MLX port of the released beam-two model."""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .net import CACHE, Net, weights

ROOT = CACHE / "beam"


class Beam(Net):
    def __init__(self, dtype=mx.float16):
        self.name = "beam"
        self.dtype = dtype
        self.eps = 1.0e-7
        self.h = 16
        self.d = 64
        self.pad = 0
        self.layers = 24
        self.rel = np.load(ROOT / "buckets.npy").astype("i4")
        assert self.rel.shape == (1023,) and np.all(self.rel == -self.rel[::-1])
        self.w = w = weights(ROOT, dtype)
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
                self.linear(rel, p + "qkv")[:, :2048]
                .reshape(512, 2, self.h, self.d)
                .transpose(1, 2, 3, 0)
            )
            self.rel_proj.append(mx.contiguous(z))
        mx.eval(w, self.rel_proj)

    def positions(self, n):
        if not 1 <= n <= 512:
            raise ValueError("Beam inputs have 1–512 tokens")
        if n in self.indices:
            return self.indices[n]
        ar = np.arange(n)
        d = self.rel[ar[:, None] - ar[None, :] + 511]
        # Only the contiguous slice of relative positions needed for this padded width.
        max_id = int(d[-1, 0])
        radius = min(256, math.ceil((max_id + 1) / 8) * 8)
        val = mx.array(d + radius)[None, None], mx.array(radius - d)[None, None], radius
        if len(self.indices) >= 32:
            self.indices.clear()
        self.indices[n] = val
        return val

    def projects(self, x):
        return mx.stack(
            [self.linear(x, p) for p in ("hop_classifier_layer", "hop_n_classifier_layer")], axis=1
        )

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
            y = y.transpose(0, 2, 1, 3).reshape(batch, n, 1024)
            # The final output classifier only depends on the first token of the last layer.
            if i == self.layers - 1:
                x = x[:, :1]
                y = y[:, :1]
            y = self.linear(y, p + "attention.output.dense")
            x = self.norm(x + y, p + "attention.output.LayerNorm")
            z = self.linear(nn.gelu(self.linear(x, p + "intermediate.dense")), p + "output.dense")
            x = self.norm(x + z, p + "output.LayerNorm")
        return x[:, 0]

    def compute(self, ids, mask, hop):
        state = self.state(mx.array(ids), mx.array(mask))
        return self.linear(state, "hop_classifier_layer" if hop == 1 else "hop_n_classifier_layer")[
            :, 1
        ]

    def run(self, arrays, hop=2, batch=12):
        if hop not in (1, 2) or batch < 1:
            raise ValueError("Invalid beam settings")
        lengths = np.fromiter(map(len, arrays), int, count=len(arrays))
        if not len(lengths):
            return np.zeros(0, "f")
        if lengths.min() < 1 or lengths.max() > 512:
            raise ValueError("Invalid input width")
        idx = np.argsort(lengths, kind="stable")
        out = np.zeros(len(arrays), "f")
        for lo in range(0, len(idx), batch):
            sel = idx[lo : lo + batch]
            width = math.ceil(lengths[sel[-1]] / 8) * 8
            ids = np.zeros((len(sel), width), "i4")
            for j, i in enumerate(sel):
                ids[j, : lengths[i]] = arrays[i]
            valid = np.arange(width)[None, :] < lengths[sel, None]
            out[sel] = np.array(self.compute(ids, valid, hop))
        if not np.isfinite(out).all():
            raise ArithmeticError("Non-finite beam model output")
        return out
