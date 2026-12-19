"""MLX insertion of one incoming message for each dormant word. Receivers stay sparse."""

from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from .aspen import WIDTH, background
from .aspen_device import respond, update
from .hornbeam import DEPTHS, METHODS, write_bill
from .pine_data import chunks
from .poplar_device import send
from .rowan import check
from .split import embed, layers
from .tamarind import fingerprint

mx.set_cache_limit(120 * 1024**2)


def store_documents(net, stream, depth, block=32):
    check(depth in DEPTHS)
    start = clock()
    rows = np.empty((len(stream.ids), WIDTH), np.float16)
    n = np.diff(stream.ptr)
    covered = np.zeros(len(n), bool)
    active = padded = batches = pad = 0
    for ix in chunks(n, batch=block):
        segments = [stream.tokens(j) for j in ix]
        x, d, pos, valid = background(segments)
        h = embed(net, *map(mx.array, (x, d, pos)))
        u = layers(net, h, mx.array(valid), 0, depth)
        a = np.asarray(u)
        check(np.isfinite(a).all() and a.dtype == np.float16 and not covered[ix].any())
        covered[ix] = True
        for j, k in enumerate(ix):
            rows[stream.ptr[k] : stream.ptr[k + 1]] = a[j, 2 : n[k] + 2]
        v, w = write_bill(n[ix], depth, x.shape[1])
        active += v
        padded += w
        batches += 1
        pad += x.size
    check(covered.all() and rows.nbytes == len(rows) * 768)
    elapsed = clock() - start
    return rows, dict(
        depth=depth,
        documents=len(n),
        positions=len(rows),
        bytes=rows.nbytes,
        batches=batches,
        padded=pad,
        mac=active,
        padded_mac=padded,
        seconds=elapsed,
        sha=fingerprint(rows),
    )


def dense(net, p, depth):
    x = embed(net, mx.array(p.ids), mx.array(p.types), mx.arange(p.ids.shape[1]))
    return layers(net, x, mx.array(p.valid), 0, depth)


def sparse(net, p, path, depth):
    x = embed(net, mx.array(p.ids), mx.array(p.types), mx.arange(p.ids.shape[1]))
    x = send(net, x, mx.array(p.valid), mx.array(path.early), 0)
    x = layers(net, x, mx.array(path.first), 1, min(depth, 6))
    if depth > 6:
        x = send(net, x, mx.array(path.first), mx.array(path.gather), 6)
        x = layers(net, x, mx.array(path.final), 7, depth)
    return x


def finish(net, path, depth, x):
    if depth < 6:
        x = layers(net, x, mx.array(path.first), depth + 1, 6)
        x = send(net, x, mx.array(path.first), mx.array(path.gather), 6)
        depth = 6
    x = layers(net, x, mx.array(path.final), depth + 1, 12)
    return net.linear(x, "qa_outputs").astype(mx.float32)


def pull(x, index):
    return mx.take_along_axis(x, mx.array(index)[:, :, None], axis=1)


def patch_values(h, table, patch):
    z = mx.array(table[patch.source]).astype(h.dtype)
    t = mx.array(table[patch.target]).astype(h.dtype)
    return t, h - z


def restore(method, patch, t, residual):
    if method in ("document", "masked"):
        return t
    if method == "mean":
        weights = patch.word / patch.word.sum(1, keepdims=True)
        return t + (residual * mx.array(weights.astype("f"))[:, :, None].astype(t.dtype)).sum(
            1, keepdims=True
        )
    if method == "nearest":
        return t + pull(residual, np.where(patch.t > 0.5, patch.b, patch.a))
    check(method in ("half", "harmonic"))
    left = pull(residual, patch.a)
    right = pull(residual, patch.b)
    field = left + mx.array(patch.t)[:, :, None].astype(t.dtype) * (right - left)
    return t + (0.5 * field if method == "half" else field)


def live_table(net, x, depth):
    return net.linear(x, f"encoder.layer.{depth}.attention.self.qkv")


def message(net, states, depth):
    layer = f"encoder.layer.{depth}.attention.self.qkv"
    return mx.addmm(net.w[layer + ".bias"][WIDTH:], states, net.w[layer + ".weight"][WIDTH:].T)


def expanded(net, qkv, kv, patch, masked=False):
    visible = patch.available
    if masked:
        visible = visible & (patch.index < qkv.shape[1])
    return respond(net, qkv, kv, mx.array(patch.index), mx.array(visible)[:, None, None, :])


def error2(x, y, keep):
    e = mx.where(mx.array(keep)[:, :, None], x.astype(mx.float32) - y.astype(mx.float32), 0.0)
    return mx.sum(e * e, axis=(1, 2))


def observe(net, pack, path, depth, patch, table, full, base):
    """The full-pair state is used only for the fresh control and error measurements."""
    live = sparse(net, pack, path, depth)
    qkv = live_table(net, live, depth)
    old, change = patch_values(live, table, patch)
    benchmark = pull(full, patch.originals())
    actual = expanded(net, qkv, message(net, benchmark, depth), patch)
    mx.eval(live, qkv, old, change, benchmark, actual)
    decisions = []
    residuals = []
    eligible = patch.live & ~patch.fallback[:, None]
    for name in METHODS:
        if name == "fresh":
            state, context = benchmark, actual
        else:
            state = restore(name, patch, old, change)
            context = expanded(net, qkv, message(net, state, depth), patch, name == "masked")
        v = update(net, depth, live, context)
        scores = finish(net, path, depth, v)
        err = mx.stack(
            [error2(state, benchmark, patch.removed), error2(context, actual, eligible)], axis=1
        )
        mx.eval(scores, err)
        answer = pack.choose(path.scatter(np.asarray(scores)), path.keep)
        answer[patch.fallback] = base[patch.fallback]
        decisions.append(answer)
        residuals.append(np.asarray(err))
    got = np.stack(decisions)
    diffs = np.stack(residuals)
    check(np.isfinite(got).all() and np.isfinite(diffs).all() and not diffs[-1].any())
    return got, diffs, patch.removed.sum(1), eligible.sum(1)
