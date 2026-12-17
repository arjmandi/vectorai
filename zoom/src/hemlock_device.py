"""Time the compact and rectangular implementations with identical token coordinates."""

from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from .aspen import WIDTH
from .aspen_device import update
from .hemlock import CONTROL, MODES, F, Rows, order, pick, scatter, starts, surviving
from .maple import forecast
from .pine_data import chunks
from .pine_score import choose
from .poplar import layout
from .poplar_device import send
from .rowan import check
from .split import embed, layers


def packed(net, x, rows, first, last):
    index = mx.array(rows.index)
    mask = mx.array(rows.valid)[:, None, None, :]
    kept = mx.array(rows.compact)
    for i in range(first, last):
        qkv = net.linear(x, f"encoder.layer.{i}.attention.self.qkv")
        a = net.att(qkv[index], mask).reshape(-1, WIDTH)[kept]
        x = update(net, i, x, a)
    return x


def final_message(net, x, incoming, outgoing, locations, i):
    target = f"encoder.layer.{i}.attention.self.qkv"
    w = net.w[target + ".weight"]
    b = net.w[target + ".bias"]
    y = x[mx.array(incoming.cut(locations, outgoing))]
    q = mx.addmm(b[:WIDTH], y, w[:WIDTH].T)[mx.array(outgoing.index)]
    kv = mx.addmm(b[WIDTH:], x, w[WIDTH:].T)[mx.array(incoming.index)]

    def heads(z):
        return z.reshape(z.shape[0], z.shape[1], net.h, net.d).transpose(0, 2, 1, 3)

    k, v = map(heads, mx.split(kv, 2, axis=-1))
    value = mx.fast.scaled_dot_product_attention(
        heads(q), k, v, scale=net.d**-0.5, mask=mx.array(incoming.valid)[:, None, None, :]
    )
    a = value.transpose(0, 2, 1, 3).reshape(-1, WIDTH)[mx.array(outgoing.compact)]
    return update(net, i, y, a)


def begin(net, pack, ix, compact, rows):
    if compact:
        ids = mx.array(pack.ids[ix, : rows.valid.shape[1]][rows.valid])
        typ = mx.array(pack.types[ix, : rows.valid.shape[1]][rows.valid])
        return embed(net, ids, typ, mx.array(rows.pos))
    w = rows.valid.shape[1]
    return embed(net, mx.array(pack.ids[ix, :w]), mx.array(pack.types[ix, :w]), mx.arange(w))


def stage(net, x, widths, ix, depth, path, compact):
    incoming, outgoing = pick(widths, ix, depth)
    pos = surviving(path, ix, depth)[:, : outgoing.valid.shape[1]]
    i = 6 * depth
    if compact:
        h = final_message(net, x, incoming, outgoing, pos, i)
        return packed(net, h, outgoing, i + 1, i + 6)
    h = send(net, x, mx.array(incoming.valid), mx.array(pos), i)
    return layers(net, h, mx.array(outgoing.valid), i + 1, i + 6)


def score(net, x):
    return np.asarray(net.linear(x, "qa_outputs").astype(mx.float32))


def execute(net, pack, path, widths, pair, compact, separate):
    first, last = pair
    out = np.zeros((*pack.ids.shape, 2), "f")
    cache = []
    t = clock()
    for ix in first:
        rows = Rows.make(widths[ix, 0])
        x = begin(net, pack, ix, compact, rows)
        if path is None:
            y = (
                packed(net, x, rows, 0, 12)
                if compact
                else layers(net, x, mx.array(rows.valid), 0, 12)
            )
        else:
            h = stage(net, x, widths, ix, 0, path, compact)
            if separate:
                if not compact:
                    h = h.reshape(-1, WIDTH)[mx.array(Rows.make(widths[ix, 1]).compact)]
                mx.eval(h)
                cache.append(h)
                continue
            y = stage(net, h, widths, ix, 1, path, compact)
        idx, z = scatter(pack, ix, path, score(net, y), compact)
        out[idx] = z
    top = clock()
    mid = top
    if separate:
        start = starts(widths[:, 1], first)
        cache = mx.concatenate(cache)
        mx.eval(cache)
        mid = clock()
        for ix in last:
            rows = Rows.make(widths[ix, 1])
            addr = (
                rows.link(start[ix])
                if compact
                else start[ix, None]
                + np.where(rows.valid, np.arange(rows.valid.shape[1], dtype="i"), 0)
            )
            h = cache[mx.array(addr)]
            y = stage(net, h, widths, ix, 1, path, compact)
            idx, z = scatter(pack, ix, path, score(net, y), compact)
            out[idx] = z
    return out, dict(head=top - t, join=mid - top, tail=clock() - mid)


def fresh(data, memory, model, n):
    length = int(np.diff(data.ptr[: n + 1]).max() - 1)
    result = np.zeros((n, length, 5), "f")
    for ix in chunks(data.lengths[:n], batch=64):
        args = memory.inputs(data.ask[ix], data.addr[ix])
        guess = forecast(model, args)
        result[ix, : guess.shape[1]] = guess
    return result


def run(data, memory, model, nets, mode, n):
    check(mode in MODES and n > 0 and n % 32 == 0)
    full = mode in CONTROL
    compact = mode.endswith("_flat")
    separate = mode.startswith("sort")
    net = nets[int(mode == "adapted" or not full)]
    mx.synchronize()
    start = clock()
    pack = data.batch(np.arange(n))
    tick = clock()
    v = None if full else fresh(data, memory, model, n)
    field = clock()
    path = None if full else layout(pack, v, "heat", F)
    widths = (
        np.repeat(pack.bill[:, None], 3, axis=1)
        if full
        else np.column_stack((pack.bill, path.first.sum(1), path.final.sum(1)))
    )
    pair = order(widths, separate)
    ready = clock()
    out, parts = execute(net, pack, path, widths, pair, compact, separate)
    output = clock()
    reply = pack.choose(out, None if full else path.keep)
    winner = choose(reply, data.addr[:n])
    mx.synchronize()
    end = clock()
    stats = dict(
        seconds=end - start,
        inputs=tick - start,
        field=field - tick,
        plan=ready - field,
        reader=output - ready,
        **parts,
        finish=end - output,
    )
    return reply, winner, v, path, widths, pair, stats
