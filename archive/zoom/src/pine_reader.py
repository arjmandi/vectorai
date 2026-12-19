"""Only the paid rows enter each block. Position numbers never close a gap."""

import mlx.core as mx
import numpy as np

from .pine_data import TEMP, receipt, student
from .rowan import check
from .rowan_data import digest
from .split import embed, layers


def infer(net, ids, types, position, first, gather, final):
    early = layers(net, embed(net, ids, types, position), first, 0, 6)
    late = mx.take_along_axis(early, gather[:, :, None], axis=1)
    y = layers(net, late, final, 6, 12)
    return net.linear(y, "qa_outputs").astype(mx.float32)


def read(net, pack, layout):
    result = infer(net, *map(mx.array, layout.inputs()))
    return pack.choose(layout.scatter(np.asarray(result)), layout.keep)


def update_keys(weights):
    return {
        k: v for k, v in weights.items() if k.startswith("encoder.") or k.startswith("qa_outputs.")
    }


def restore(net, pilot):
    f = student(pilot)
    rows = receipt("pine_pilot" if pilot else "pine_fit")
    check(min(rows, key=lambda x: float(x["valid"]))["sha256"] == digest(f) == rows[-1]["sha256"])
    weights = mx.load(str(f))
    check(
        set(weights) == set(update_keys(net.w))
        and all(net.w[k].shape == v.shape and v.dtype == mx.float16 for k, v in weights.items())
    )
    net.w.update(weights)
    mx.eval(net.w)


def loss(y, target, mass, allowed, mark):
    ok = allowed[:, :, None]

    def logp(t):
        score = mx.where(ok, y / t, -1.0e6)
        return score - mx.logsumexp(score, axis=1, keepdims=True)

    logq = mx.log(mx.maximum(mass, 1.0e-30)) - mx.log(
        mx.maximum(mass.sum(1, keepdims=True), 1.0e-30)
    )
    relative = (mass * (logq - logp(TEMP))).sum(1) * TEMP**2
    labels = mx.take_along_axis(logp(1.0), mx.maximum(0, mark)[:, None], axis=1)[:, 0]
    hard = mx.where(mark >= 0, -labels, 0.0)
    error = mx.abs(y - target)
    huber = mx.where(error < 1.0, 0.5 * error**2, error - 0.5)
    score = (huber * ok).sum(1) / allowed.sum(1, keepdims=True) + huber[:, 0]
    return (relative + 0.20 * hard + 0.05 * score).mean()
