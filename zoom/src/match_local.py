"""Diagnostics of static memory and copied request states on the unmodified model's trajectory."""

import mlx.core as mx
import numpy as np

from .folio_cache import Bank
from .folio_local import sample_tail
from .folio_reader import tokens
from .match_pack import Ragged, fill
from .orbit_first import Case, joint, kv, query
from .spine_state import normalize


def padded(bank):
    """Expand grouped memory only for post-run auditing. Recover the native order of heads."""
    if not isinstance(bank, Ragged):
        if bank.packed:
            return Bank(bank.offset, *bank.unpack())
        return bank
    records = [None] * len(bank.sizes)
    width = max(bank.sizes)
    for indices, b in zip(bank.groups, bank.blocks, strict=True):
        for j, g in enumerate(indices):
            n = bank.sizes[g]
            bias = mx.zeros((n,)) if b.bias is None else b.bias[j, :n]
            records[g] = [
                fill(b.key[j, :n], width, 0),
                fill(b.value[j, :n], width, 0),
                fill(bias, width, -mx.inf),
            ]
    return Bank(bank.offset, *(mx.stack(t) for t in zip(*records, strict=True)))


def request(layer, h, offset, limit=12):
    a = layer.self_attn
    x = layer.input_layernorm(h)
    pos = mx.array(sample_tail(x.shape[1], limit), dtype=mx.int32)
    k, v = kv(a, x, offset)
    q = mx.take(a.rope(query(a, x), offset=offset)[0], pos, axis=1)
    q = q.reshape(a.n_kv_heads, -1, q.shape[-1])
    last = mx.tile(pos, a.n_heads // a.n_kv_heads)
    mx.eval(q, k, v, last)
    return q, k, v, last


def residual(stored, layer, frame, depth):
    """Inactive-token state prediction vs true state at this depth, before the layer gain."""
    r = frame.route
    if r is None or depth < r.stop or r.mode not in ("copy", "slope", "state", "two"):
        return None
    b = stored[0].shape[1] - r.tail
    if b <= 0:
        return None
    end = stored[r.stop][:, :b]
    eps = layer.args.rms_norm_eps
    exact = normalize(stored[depth][:, :b], eps)
    if r.mode == "copy":
        pred = normalize(end, eps)
    else:
        p = frame.path
        features = p.inputs(end, stored[r.stop - p.gap][:, :b])
        pred = p.predict(depth, features)
    return mx.stack([mx.sum((pred - exact) ** 2), mx.sum(exact**2)])


def observe(net, frames, tail):
    baseline = frames["full"].banks
    h = net.model.embed_tokens(tokens(tail))
    records = []
    stored = []
    for i, (layer, b) in enumerate(zip(net.layers, baseline, strict=True)):
        stored.append(h)
        args = request(layer, h, b.offset)
        value, rate = joint(Case(b), *args)[:2]
        n = args[0].shape[0] * args[0].shape[1]
        power = mx.stack([mx.sum(value**2), mx.sum(rate**2)])
        entries = []
        labels = []
        for tag, frame in frames.items():
            if tag in ("blank", "native"):
                continue
            if frame.route is not None:
                z = residual(stored, layer, frame, i)
                if z is not None:
                    entries.append(mx.concatenate([z, mx.zeros((2,))]))
                    labels.append((tag, "state", len(tail) - frame.route.tail))
                continue
            c = None if frame.updates is None else frame.updates[i]
            actual, velocity = joint(Case(padded(frame.banks[i]), c), *args)[:2]
            err = mx.stack([mx.sum((value - actual) ** 2), mx.sum((rate - velocity) ** 2)])
            entries.append(mx.concatenate([err, power]))
            labels.append((tag, "bank", n))
        h = layer(h, b.mask(len(tail), 1), b)
        obs = mx.stack(entries)
        mx.eval(obs, h)
        table = np.asarray(obs).astype(float)
        if not np.isfinite(table).all() or np.min(table) < 0.0:
            raise ArithmeticError("Invalid head or state measurement")
        for (tag, kind, count), (a, t, m, u) in zip(labels, table, strict=True):
            state = kind == "state"
            records.append(
                dict(
                    name=tag,
                    layer=i,
                    kind=kind,
                    n=count,
                    error=float(a),
                    norm=float(t if state else m),
                    change=None if state else float(t),
                    power=None if state else float(u),
                )
            )
    return records
