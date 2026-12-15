"""Learn keys, log weights and values under matched training schedules."""

import math

import numpy as np
import torch

from .tangent import Memory


def predict(q, k, b, v, derivatives):
    x = (q @ k.T) / math.sqrt(q.shape[1])
    score = x + b
    z = torch.logsumexp(score, dim=1)
    p = torch.softmax(score, dim=1)
    y = p @ v
    if not derivatives:
        return y, z
    slope = (p * x).sum(dim=1)
    d = (p * (x - slope[:, None])) @ v
    return y, z, d, slope


def objective(pred, target, energy):
    y, z = pred[:2]
    true, normal = target[:2]
    loss = (y - true).square().sum(dim=1).mean() / energy + 0.05 * (z - normal).square().mean()
    if len(pred) == 4:
        d, slope = pred[2:]
        deriv, first = target[2:]
        loss = loss + 0.125 * (
            (d - deriv).square().sum(dim=1).mean() / energy + 0.05 * (slope - first).square().mean()
        )
    return loss


def encode(q, truth, memory, h, field, checkpoints=(64, 256), batch=128):
    if (
        type(field) is not bool
        or not len(q)
        or not checkpoints
        or tuple(sorted(set(checkpoints))) != checkpoints
        or checkpoints[0] < 1
        or batch < 1
        or len(q) != len(truth.y)
    ):
        raise ValueError("Check training configuration")
    base = [torch.tensor(x, dtype=torch.float32) for x in (memory.k, memory.b, memory.v)]
    scales = [x.std(dim=0, unbiased=False).clamp(min=0.01) if x.ndim == 2 else 1.0 for x in base]
    diff = [torch.nn.Parameter(torch.zeros_like(x)) for x in base]

    def coefficients():
        return tuple(x + s * d for x, s, d in zip(base, scales, diff, strict=True))

    train = torch.tensor(q, dtype=torch.float32)
    count = 4 if field else 2
    labels = tuple(torch.tensor(x, dtype=torch.float32) for x in truth.as_tuple()[:count])
    energy = max(truth.energy / len(train), 1e-30)
    rng = np.random.default_rng(7153 + h)
    optimizer = torch.optim.Adam(diff, lr=0.02)
    steps = checkpoints[-1]
    result = {}
    cursor = len(q)
    for step in range(steps):
        if cursor >= len(q):
            ids = rng.permutation(len(q))
            cursor = 0
        idx = torch.as_tensor(ids[cursor : cursor + batch])
        cursor += batch
        optimizer.param_groups[0]["lr"] = 0.002 + 0.009 * (
            1 + math.cos(math.pi * step / max(1, steps - 1))
        )
        optimizer.zero_grad(set_to_none=True)
        pred = predict(train[idx], *coefficients(), field)
        loss = objective(pred, tuple(x[idx] for x in labels), energy)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(diff, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step + 1 in checkpoints:
            with torch.no_grad():
                result[step + 1] = Memory(*(x.numpy().copy() for x in coefficients()))
    return result
