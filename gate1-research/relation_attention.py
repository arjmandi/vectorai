"""Shared content prior. No answer supervision, document memory or learned integrator."""

import math

import numpy as np
import torch
from torch import nn

WIDTH = 96
HEADS = 4
SIZE = 16
SPAN = 12
CHANNELS = HEADS * SIZE


def features(d, p):
    """Project public directions. No document-dependent normalization."""
    x = (d - p["origin"]) @ p["axes"]
    x[:4] = 0
    return torch.as_tensor(x, dtype=torch.float32)


def geometry(n):
    if n < 2:
        raise ValueError("A neighbor is required")
    position = torch.arange(n)
    offset = position[None, :] - position[:, None]
    steps = offset.abs().to(torch.float32)
    log_distance = torch.log1p(steps)
    bucket = offset.clamp(-SPAN, SPAN) + SPAN
    return bucket, log_distance, offset == 0


class Context(nn.Module):
    """Score each proposed direction against a message from all other positions."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(2 * WIDTH, CHANNELS)
        self.key = nn.Linear(WIDTH, CHANNELS, bias=False)
        self.value = nn.Linear(WIDTH, CHANNELS, bias=False)
        self.emit = nn.Linear(CHANNELS, WIDTH, bias=False)
        self.up = nn.Linear(CHANNELS, 96)
        self.down = nn.Linear(96, WIDTH, bias=False)
        self.distance = nn.Parameter(torch.tensor([2.0, 2.0, 1.3, 0.2]))
        start = torch.zeros((HEADS, 2 * SPAN + 1))
        start[0, SPAN - 1] = 2
        start[1, SPAN + 1] = 2
        start[2, SPAN - 2] = 1
        self.bias = nn.Parameter(start)
        self.mask = nn.Dropout(0.10)

    def weights(self, guide, center, state, setup):
        b, n, _ = guide.shape

        def split(x):
            return x.view(b, n, HEADS, SIZE).transpose(1, 2)

        q = split(self.query(torch.cat([guide, center], dim=-1)))
        k = split(self.key(state))
        values = split(self.value(state))
        bucket, steps, diag = setup
        position = self.bias[:, bucket] - self.distance[:, None, None] * steps
        raw = q @ k.transpose(-1, -2) / math.sqrt(SIZE) + position
        scores = raw.masked_fill(diag, -torch.inf)
        return torch.softmax(scores, dim=-1), values

    def forward(self, guide, center, state, setup):
        a, v = self.weights(guide, center, state, setup)
        b, n, _ = state.shape
        raw = (a @ v).transpose(1, 2).reshape(b, n, CHANNELS)
        x = self.mask(raw)
        return (self.emit(x) + self.down(torch.tanh(self.up(x)))) / math.sqrt(WIDTH)


def network(bank):
    net = Context()
    net.load_state_dict({k: torch.from_numpy(np.asarray(bank[k])) for k in net.state_dict()})
    return net.requires_grad_(False).eval()
