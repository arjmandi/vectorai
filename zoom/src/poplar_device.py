"""Split the last projection of departing keys from the updates of surviving queries."""

import mlx.core as mx
import numpy as np

from .aspen import WIDTH
from .aspen_device import update
from .poplar import inputs
from .split import embed, layers


def send(net, x, live, index, i):
    newly = mx.take_along_axis(x, index[:, :, None], axis=1)
    target = f"encoder.layer.{i}.attention.self.qkv"
    w = net.w[target + ".weight"]
    b = net.w[target + ".bias"]
    q = mx.addmm(b[:WIDTH], newly, w[:WIDTH].T)
    pair = mx.addmm(b[WIDTH:], x, w[WIDTH:].T)

    def heads(z):
        return z.reshape(z.shape[0], z.shape[1], net.h, net.d).transpose(0, 2, 1, 3)

    k, v = map(heads, mx.split(pair, 2, axis=-1))
    value = mx.fast.scaled_dot_product_attention(
        heads(q), k, v, scale=net.d**-0.5, mask=live[:, None, None, :]
    )
    a = value.transpose(0, 2, 1, 3).reshape(newly.shape)
    return update(net, i, newly, a)


def infer(net, ids, types, position, first, gather, final, all_valid, seventh):
    if all_valid is None:
        x = embed(net, ids, types, position)
        start = 0
    else:
        x = embed(net, ids, types, mx.arange(ids.shape[1]))
        x = send(net, x, all_valid, position, 0)
        start = 1
    x = layers(net, x, first, start, 6)
    if seventh:
        x = send(net, x, first, gather, 6)
        start = 7
    else:
        x = mx.take_along_axis(x, gather[:, :, None], axis=1)
        start = 6
    x = layers(net, x, final, start, 12)
    return net.linear(x, "qa_outputs").astype(mx.float32)


def arguments(pack, path, mode, method):
    arrays, last = inputs(pack, path, mode, method)
    return (*(mx.array(z) if z is not None else None for z in arrays), last)


def read(net, pack, path, mode, method):
    y = infer(net, *arguments(pack, path, mode, method))
    return pack.choose(path.scatter(np.asarray(y)), path.keep)
