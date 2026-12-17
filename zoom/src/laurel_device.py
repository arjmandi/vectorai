"""Legal interval loss. Only the deployed model's own scores receive gradients."""

import mlx.core as mx

from .laurel import PREFERENCE, WEIGHT, save_name
from .pine_data import TEMP, receipt
from .pine_reader import loss, update_keys
from .rowan import check
from .rowan_data import digest


def joint(y, last, valid, teacher, cost):
    z = (y[:, :, 0, None] + y[:, :, 1][mx.arange(y.shape[0])[:, None, None], last]) / TEMP
    z = mx.where(valid, z, -1.0e6)
    logp = z - mx.logsumexp(z, axis=(1, 2), keepdims=True)
    return (-teacher * logp + PREFERENCE * cost * mx.exp(logp)).sum((1, 2)).mean()


def criterion(y, labels):
    val = loss(y, *labels[:4])
    if len(labels) == 4:
        return val
    check(len(labels) == 8)
    return val + WEIGHT * joint(y, *labels[4:])


def load(net, kind, pilot):
    path = save_name(kind, pilot)
    (log,) = receipt("laurel_" + kind + ("_pilot" if pilot else "_fit"))
    check(digest(path) == log["sha256"])
    raw = mx.load(str(path))
    check(
        set(raw) == set(update_keys(net.w))
        and all(net.w[k].shape == w.shape and w.dtype == mx.float16 for k, w in raw.items())
    )
    net.w.update(raw)
    mx.eval(net.w)
