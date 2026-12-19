"""Shared source and span head. No inference-time access to the training targets."""

import mlx.core as mx
import mlx.nn as nn

from .rowan import check
from .sumac import MODES, SCALES

WIDTH = 128
HEADS = 4
WEIGHTS = (0.8, 0.8, 0.42, 0.50, 0.50, 0.18, 0.12, 0.08, 0.85, 0.6)


def norm(x):
    return mx.fast.layer_norm(x, None, None, 1e-5)


def inputs(batch):
    a, b, c, d, e, f, g = batch
    return (
        mx.array(a).astype(mx.float32),
        mx.array(b),
        mx.array(c),
        mx.array(d).astype(mx.float32),
        mx.array(e),
        mx.array(f),
        mx.array(g),
    )


def directions(x, groups=HEADS):
    b, n, d = x.shape
    return x.reshape(b, n, groups, d // groups).swapaxes(1, 2)


def flatten(x):
    b, h, n, d = x.shape
    return x.swapaxes(1, 2).reshape(b, n, h * d)


def response(coeff, mode):
    check(mode in MODES)
    if mode == "direct":
        return mx.sigmoid(coeff)
    strength = nn.softplus(coeff)
    s = mx.cumsum(strength, axis=-1, reverse=True)
    return 1 / (1 + s) if mode == "solve" else 1 - s / (1 + s[..., :1])


def diffusion(x, mass, gain, drop=0):
    """x has shape batch × heads × tokens × channels, with zero padding mass."""
    b, h, n, c = x.shape
    check(
        mass.shape == (b, h, n) and gain.shape == (b, h, len(SCALES)) and 0 <= drop <= len(SCALES)
    )
    blocks = mass[..., None]
    weighted = x * blocks
    last = x
    out = mx.zeros_like(x)
    for k, size in enumerate(SCALES):
        if size:
            pad = (-n) % size
            value = weighted
            z = blocks
            if pad:
                value = mx.pad(value, [(0, 0), (0, 0), (0, pad), (0, 0)])
                z = mx.pad(z, [(0, 0), (0, 0), (0, pad), (0, 0)])
            value = value.reshape(b, h, -1, size, c).sum(3)
            z = z.reshape(b, h, -1, size, 1).sum(3)
            avg = value / mx.maximum(1e-8, z)
            current = mx.broadcast_to(avg[:, :, :, None, :], (b, h, avg.shape[2], size, c)).reshape(
                b, h, -1, c
            )[:, :, :n]
        else:
            current = weighted.sum(2, keepdims=True) / mx.maximum(
                1e-8, blocks.sum(2, keepdims=True)
            )
        if k >= drop:
            out = out + gain[:, :, k, None, None] * (last - current)
        last = current
    return mx.where(blocks > 0, out + last, 0.0)


class Reader(nn.Module):
    def __init__(self, mode):
        super().__init__()
        check(mode in MODES)
        self.mode = mode
        self.drop = nn.Dropout(0.10)
        self.question = nn.Linear(384, WIDTH)
        self.context = nn.Linear(384, WIDTH)
        self.query_key = nn.Linear(384, WIDTH)
        self.source_key = nn.Linear(384, WIDTH)
        self.pool = nn.Linear(768, WIDTH)
        self.mix = nn.Linear(6 * WIDTH + 4 * HEADS + 4, WIDTH)
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, padding=1)
        self.mass = nn.Linear(WIDTH, HEADS)
        self.strength = nn.Linear(2 * WIDTH, HEADS * len(SCALES))
        self.output = nn.Linear(4 * WIDTH, WIDTH)
        self.last = nn.Conv1d(WIDTH, WIDTH, 3, padding=1)
        self.local = nn.Linear(WIDTH, 9)
        self.pair = nn.Linear(WIDTH + 10, 1)
        self.factors = mx.array([[3.0, 0.4], [6.0, 1.0], [9.0, 1.5], [1.0, 0.0]])

    def hidden(self, q, word, mask, d, token, valid, cosine, drop=0):
        batch, n = token.shape
        ok = valid[:, :, None]
        rawq, rawd = norm(q), norm(d)
        pooled = mx.sum(rawq * mask[:, :, None], axis=1) / mask.sum(1, keepdims=True)
        request = norm(self.pool(self.drop(mx.concatenate((rawq[:, 0], pooled), axis=-1))))
        q0, d0 = self.drop(rawq), self.drop(rawd)
        u = norm(self.context(d0))
        v = norm(self.question(q0))
        key = directions(self.source_key(d0))
        lookup = directions(self.query_key(q0))
        learned = (key @ lookup.swapaxes(-2, -1)) * (HEADS / WIDTH) ** 0.5
        sim = rawd @ rawq.swapaxes(1, 2) / 384.0
        same = (token[:, :, None] == word[:, None, :]) & mask[:, None, :]
        scores = (
            learned
            + self.factors[None, :, 0, None, None] * sim[:, None]
            + self.factors[None, :, 1, None, None] * same[:, None]
        )
        rows = mx.where(mask[:, None, None, :], scores, -1.0e4)
        along = mx.softmax(rows, axis=-1, precise=True)
        across = mx.softmax(
            mx.where(valid[:, None, :, None], scores, -1.0e4), axis=-2, precise=True
        )
        center = flatten(along @ directions(v))
        source = flatten(along @ (across.swapaxes(-2, -1) @ directions(u)))
        idx = mx.arange(n)[None, :]
        count = valid.sum(1, keepdims=True)
        local = mx.stack(
            [
                mx.where(mask[:, None, :], sim, -2.0).max(2),
                same.any(2).astype(mx.float32),
                idx / count,
                mx.broadcast_to(mx.exp(-idx / 16.0), token.shape),
            ],
            -1,
        )
        features = mx.concatenate(
            [
                u,
                u * request[:, None],
                u * center,
                center,
                source,
                source * u,
                rows.max(-1).swapaxes(1, 2),
                (along * across).sum(-1).swapaxes(1, 2),
                (along * same[:, None]).sum(-1).swapaxes(1, 2),
                (along * sim[:, None]).sum(-1).swapaxes(1, 2),
                local,
            ],
            -1,
        )
        h = norm(nn.gelu(self.mix(features))) * ok
        h = norm(h + nn.gelu(self.conv(self.drop(h)))) * ok
        mean = h.sum(1) / count
        coeff = self.strength(mx.concatenate([request, mean], -1)).reshape(
            batch, HEADS, len(SCALES)
        )
        mass = (0.05 + nn.softplus(self.mass(h))).swapaxes(1, 2) * valid[:, None, :]
        field = flatten(diffusion(directions(h), mass, response(coeff, self.mode), drop))
        expand = mx.concatenate([h, field, h * field, u * request[:, None]], axis=-1)
        z = norm(h + nn.gelu(self.output(self.drop(expand)))) * ok
        z = norm(z + nn.gelu(self.last(self.drop(z)))) * ok
        return z

    def __call__(self, q, word, mask, d, token, valid, cosine, drop=0):
        z = self.hidden(q, word, mask, d, token, valid, cosine, drop)
        output = mx.where(valid[:, :, None], self.local(self.drop(z)), -1.0e4)
        count = valid.sum(1, keepdims=True)
        peak = mx.logsumexp(output, axis=1) - mx.log(count)
        att = mx.softmax(output[:, :, 8], axis=1, precise=True)
        pool = (att[:, :, None] * z).sum(1)
        global_ = mx.concatenate([pool, peak, ((cosine - 0.65) * 10)[:, None]], axis=1)
        score = self.pair(global_).squeeze(-1)
        return output, score


def losses(span, score, y):
    human, teacher, truth = y
    logp = span - mx.logsumexp(span, axis=1, keepdims=True)
    direct = -(human * logp[:, :, :3]).sum(1).mean(0) * 2
    taught = (teacher * (mx.log(mx.maximum(1.0e-20, teacher)) - logp[:, :, 3:8])).sum(1).mean(0)
    z = score.reshape(-1, 2)
    rank = (mx.logsumexp(z, axis=1) - (z * truth.reshape(-1, 2)).sum(1)).mean()
    binary = (nn.softplus(score) - score * truth).mean()
    return mx.concatenate([direct, taught, mx.stack([rank, binary])])


def objective(model, x, y):
    return (losses(*model(*x), y) * mx.array(WEIGHTS)).sum()
