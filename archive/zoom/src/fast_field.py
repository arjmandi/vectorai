"""Accelerated query-conditioned low-rank response on pre-encoded source words."""

import math

import mlx.core as mx
import mlx.nn as nn

from .aperture import Head, layer_norm


def polynomial(c, d, x, alpha=0.75, levels=6):
    """Truncate after 2**levels terms using the binary product identity. Accumulate in FP32."""
    if not 0 <= alpha < 1 or type(levels) is not int or levels < 0:
        raise ValueError("Check damping and number of expansion levels")
    c, d, x = c.astype(mx.float32), d.astype(mx.float32), x.astype(mx.float32)
    value = d @ x
    if not alpha:
        return c @ value
    power = alpha * (d @ c)
    value = (1 - alpha) * value
    for j in range(levels):
        value = value + power @ value
        if j + 1 < levels:
            power = power @ power
    return c @ value


class FastField(Head):
    def __init__(self, tag="dflow", dtype=mx.float16, levels=6):
        if tag not in ("dflow", "donce", "dlocal", "qflow", "qonce", "qlocal"):
            raise ValueError("Unknown field checkpoint")
        super().__init__(tag=tag, dtype=dtype)
        self.alpha = 0.75 if tag.endswith("flow") else 0.0
        self.local = tag.endswith("local")
        self.levels = levels

    def response(self, h, raw, values, aligned, request, mask, ok):
        x = layer_norm(h)
        z = self.linear(x, "rev")
        rel = z[:, :, :32] @ values.transpose(0, 2, 1)
        w = raw + rel * (0.5 / math.sqrt(32.0)) + z[:, :, 32:]
        c = mx.softmax(mx.where(mask[:, None, :], w, -1.0e4), axis=2, precise=True) * ok[:, :, None]
        d = (
            mx.softmax(mx.where(ok[:, None, :], w.transpose(0, 2, 1), -1.0e4), axis=2, precise=True)
            * mask[:, :, None]
        )
        y = polynomial(c, d, x, self.alpha, self.levels).astype(self.dtype)
        message = mx.concatenate([x, y, x * y, aligned, aligned * request[:, None]], axis=-1)
        return h + self.linear(nn.gelu(self.linear(message, "dialogue")), "merge")

    def forward(self, question, word, mask, doc, name, ok):
        if self.local:
            return super().forward(question, word, mask, doc, name, ok)
        # Match the trained PyTorch Field with its response inserted after the second convolution.
        keys, values, request = question
        raw, local = doc[:, :, :64], doc[:, :, 64:]
        affinity = (raw @ keys.transpose(0, 2, 1)) * 0.125
        same = (name[:, :, None] == word[:, None, :]) & mask[:, None, :]
        affinity = mx.where(mask[:, None, :], affinity, -1.0e4)
        weight = mx.softmax(affinity, axis=2, precise=True)
        aligned = weight @ values
        extra = mx.stack(
            [
                affinity.max(2),
                weight.max(2),
                same.astype(self.dtype).sum(2),
                (weight * same).sum(2),
            ],
            axis=-1,
        )
        z = mx.concatenate([local, local * request[:, None], local * aligned, extra], axis=-1)
        h = nn.gelu(self.linear(z, "mix"))
        for j, dil in enumerate([1, 2, 4, 8]):
            key = f"steps.{j}"
            v = mx.conv1d(
                h * ok[:, :, None], self.w[key + ".weight"], padding=2 * dil, dilation=dil
            )
            h = h + 0.5 * nn.gelu(v + self.w[key + ".bias"])
            if j == 1:
                h = self.response(h, affinity, values, aligned, request, mask, ok)
        return mx.where(ok[:, :, None], self.linear(h, "output"), -1.0e4)
