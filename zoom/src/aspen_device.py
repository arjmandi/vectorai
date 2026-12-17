"""MLX replay of inactive keys and values, with active queries and feedforward rows only."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .aspen import WIDTH, background, document_index
from .rowan import check
from .split import embed


def update(net, layer, x, reply):
    head = f"encoder.layer.{layer}."
    a = net.linear(reply, head + "attention.output.dense")
    x = net.norm(x + a, head + "attention.output.LayerNorm")
    z = net.linear(nn.gelu(net.linear(x, head + "intermediate.dense")), head + "output.dense")
    return net.norm(x + z, head + "output.LayerNorm")


def trajectory(net, ids, types, positions, live, slots=None, output=False):
    x = embed(net, ids, types, positions)
    cache = []
    keep = live[:, None, None, :]
    check(net.h * net.d == WIDTH and net.layers == 12)
    for layer in range(12):
        table = net.linear(x, f"encoder.layer.{layer}.attention.self.qkv")
        kv = table[:, :, WIDTH:]
        if slots is not None:
            kv = mx.take_along_axis(kv, slots[:, :, None], axis=1)
        cache.append(kv)
        if layer < 11 or output:
            x = update(net, layer, x, net.att(table, keep))
    z = net.linear(x, "qa_outputs").astype(mx.float32) if output else None
    mx.eval(cache)
    if output:
        mx.eval(z)
    return cache, z


def bank(net, pack, segments):
    slots = mx.array(document_index(pack, segments))
    shift = background(segments, pack.begin)
    inputs = background(segments)
    live = mx.array(pack.valid)
    oracle, answer = trajectory(
        net,
        mx.array(pack.ids),
        mx.array(pack.types),
        mx.arange(pack.ids.shape[1]),
        live,
        output=True,
    )
    table = {"oracle": oracle}
    for name, args in (("book", inputs), ("aligned", shift)):
        table[name] = trajectory(net, *map(mx.array, args), slots=slots)[0]
    return table, np.asarray(answer)


def respond(net, qkv, kv, index, mask):
    b, w = qkv.shape[:2]
    all_positions = mx.concatenate((qkv[:, :, WIDTH:], kv), axis=1)
    mixed = mx.take_along_axis(all_positions, index[:, :, None], axis=1)

    def heads(z):
        return z.reshape(b, z.shape[1], net.h, net.d).transpose(0, 2, 1, 3)

    q = heads(qkv[:, :, :WIDTH])
    k, v = (heads(u) for u in mx.split(mixed, 2, axis=-1))
    value = mx.fast.scaled_dot_product_attention(q, k, v, scale=net.d**-0.5, mask=mask)
    return value.transpose(0, 2, 1, 3).reshape(b, w, WIDTH)


def evolve(net, inputs, cache, active, plan):
    ids, typ, pos, early, gather, late = inputs
    x = embed(net, ids, typ, pos)
    for layer in range(12):
        if layer == 6:
            x = mx.take_along_axis(x, gather[:, :, None], axis=1)
        z = net.linear(x, f"encoder.layer.{layer}.attention.self.qkv")
        if plan.start <= layer < plan.stop:
            index, mask = active[int(layer >= 6)]
            a = respond(net, z, cache[layer], index, mask)
        else:
            mask = early if layer < 6 else late
            a = net.att(z, mask[:, None, None, :])
        x = update(net, layer, x, a)
    return net.linear(x, "qa_outputs").astype(mx.float32)


def routing(net, path, weight):
    def arrays(route):
        mask = mx.array(route.mask(weight))
        return mx.array(route.index), mask if weight == 1 else mask.astype(net.dtype)

    return arrays(path.early), arrays(path.late)


def restore(net, path, table, plan):
    active = routing(net, path, plan.weight)
    inputs = tuple(map(mx.array, path.layout.inputs()))
    y = evolve(net, inputs, table.get(plan.source), active, plan)
    return path.layout.scatter(np.asarray(y))
