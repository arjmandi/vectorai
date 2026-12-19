"""A small network predicting the two endpoints and three context fields before reading."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .maple_data import WEIGHTS
from .rowan import check

WIDTH = 64


def inputs(data):
    q, word, mask, term, gate, d, token, valid = data
    return (
        mx.array(q).astype(mx.float32),
        mx.array(word),
        mx.array(mask),
        mx.array(term).astype(mx.float32),
        mx.array(gate).astype(mx.float32),
        mx.array(d).astype(mx.float32),
        mx.array(token),
        mx.array(valid),
    )


def norm(x):
    return mx.fast.layer_norm(x, None, None, 1.0e-5)


class Selector(nn.Module):
    """Align in both directions. Zero all padding inputs to the spatial updates."""

    def __init__(self):
        super().__init__()
        self.question = nn.Linear(384, WIDTH)
        self.lookup = nn.Linear(384, WIDTH)
        self.request = nn.Linear(768, WIDTH)
        self.key = nn.Linear(160, WIDTH)
        self.value = nn.Linear(160, WIDTH)
        self.mix = nn.Linear(5 * WIDTH + 12, WIDTH)
        self.updates = [nn.Conv1d(WIDTH, WIDTH, 3, padding=d, dilation=d) for d in (1, 2, 4, 8)]
        self.output = nn.Linear(WIDTH, 5)
        self.drop = nn.Dropout(0.10)
        self.log_weight = mx.array([7.0, 1.5, 1.0])

    def __call__(self, q, word, mask, term, gate, d, token, valid):
        raw = norm(q)
        scaled = mx.concatenate((d[:, :, :96], 8.0 * d[:, :, 96:]), axis=-1)
        pool = (raw * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
        request = self.request(self.drop(mx.concatenate((raw[:, 0], pool), axis=-1)))
        x = self.drop(scaled)
        v = norm(self.value(x))
        h = self.drop(raw)
        sim = d[:, :, 96:] @ term.swapaxes(1, 2)
        same = (token[:, :, None] == word[:, None, :]) & mask[:, None, :]
        raw_score = (self.key(x) @ self.lookup(h).swapaxes(1, 2)) * (WIDTH**-0.5)
        logits = (
            raw_score
            + self.log_weight[0] * sim
            + self.log_weight[1] * same
            + self.log_weight[2] * gate[:, None, :]
        )
        logits = mx.where(mask[:, None, :], logits, -1.0e4)
        along = mx.softmax(logits, axis=2, precise=True)
        across = (
            mx.softmax(mx.where(valid[:, :, None], logits, -1.0e4), axis=1, precise=True)
            * mask[:, None, :]
        )
        aligned = along @ self.question(h)
        partner = along @ (across.swapaxes(1, 2) @ v)
        dot = (across * gate[:, None, :]).sum(2)
        ar = mx.arange(token.shape[1], dtype=mx.float32)[None, :]
        pos = ar / mx.maximum(1.0, valid.sum(1, keepdims=True) - 1)
        extra = mx.stack(
            (
                logits.max(2),
                along.max(2),
                across.max(2),
                dot,
                (along * gate[:, None, :]).sum(2),
                same.astype(mx.float32).sum(2),
                (along * same).sum(2),
                mx.where(mask[:, None, :], sim, -2.0).max(2),
                mx.where(mask[:, None, :], raw_score, -1.0e4).max(2),
                (along * across).sum(2),
                pos,
                mx.broadcast_to(mx.exp(-ar / 12.0), token.shape),
            ),
            axis=-1,
        )
        z = mx.concatenate((v, v * request[:, None], v * aligned, partner, aligned, extra), axis=-1)
        context = nn.gelu(self.mix(z))
        for layer in self.updates:
            change = layer(self.drop(norm(context)) * valid[:, :, None])
            context = context + 0.5 * nn.gelu(change)
        return mx.where(valid[:, :, None], self.output(context), -1.0e4)


def divergence(logits, y):
    logp = logits - mx.logsumexp(logits, axis=1, keepdims=True)
    truth = mx.log(mx.maximum(1.0e-20, y))
    return (y * (truth - logp)).sum(1)


def objective(model, x, y):
    terms = divergence(model(*x), y)
    return (terms * mx.array(WEIGHTS)).sum(1).mean()


def forecast(model, data):
    if model.training:
        raise ValueError("Prediction cannot use dropout")
    z = model(*inputs(data))
    v = np.asarray(mx.softmax(z, axis=1, precise=True))
    check(
        v.shape == (*data[-1].shape, 5)
        and np.isfinite(v).all()
        and np.all(np.abs(v.sum(1) - 1) < 1.0e-4)
        and not v[~data[-1]].any()
    )
    return v
