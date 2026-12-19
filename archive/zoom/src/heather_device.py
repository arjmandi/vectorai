"""Causal document blocks, independent suffixes, and attention fields on the frozen model."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .folio_reader import internal_query
from .guten import check
from .hazel_device import Memory
from .heather_flow import BANDS, HEADS, LAYERS, MIX, TERMS, K, words

SAMPLED = (0, 17, 35)
SUBSET = (0, 13, 31)
CHUNK = 512


class Holder:
    def __init__(self):
        self.offset = 0
        self.key = None
        self.value = None

    def update_and_fetch(self, keys, values):
        check(keys.shape == values.shape and keys.shape[0] == 1)
        if self.offset == 0:
            self.key, self.value = keys, values
        else:
            self.key = mx.concatenate([self.key, keys], axis=2)
            self.value = mx.concatenate([self.value, values], axis=2)
        self.offset += keys.shape[2]
        check(self.key.shape[2] == self.offset)
        return self.key, self.value


def causal(n, r):
    return mx.arange(n + r)[None, :] <= n + mx.arange(r)[:, None]


def context(net, seq, chunk=CHUNK):
    n = len(seq)
    check(n >= 1 and chunk >= 1 and len(net.layers) == LAYERS)
    cache = [Holder() for _ in net.layers]
    for i in range(0, n, chunk):
        z = mx.array(seq[i : i + chunk].tolist(), dtype=mx.int32)[None]
        h = net.model(z, mask=causal(i, z.shape[1]), cache=cache)
        mx.eval(h, *(x for v in cache for x in (v.key, v.value)))
    check(all(v.offset == n for v in cache))
    return [Memory(n, state.key, state.value) for state in cache]


def tensor(x):
    return np.array(x.astype(mx.float32))


def project(layer, h, c):
    m = h.shape[1]
    a = layer.self_attn
    q = internal_query(layer, h, c.offset)
    s = layer.input_layernorm(h)
    g = a.n_kv_heads
    k = a.k_norm(a.k_proj(s).reshape(1, m, g, -1))
    k = a.rope(k.transpose(0, 2, 1, 3), offset=c.offset)
    keys = mx.concatenate([c.key, k], axis=2)[0]
    check(q.shape == (HEADS, m, 128) and keys.shape == (g, c.offset + m, 128))
    return q, keys


def response(q, keys, scale, x, request, mask):
    h, m, d = q.shape
    g, width, _ = keys.shape
    a = q.astype(mx.float32).reshape(g, (h // g) * m, d) * scale
    v = keys.astype(mx.float32).transpose(0, 2, 1)
    score = (a @ v).reshape(h, m, width)
    dist = mx.softmax(mx.where(mask[None], score, -mx.inf), axis=-1)
    y = mx.stack([mx.mean(dist[:, :request], axis=1), dist[:, -1]], axis=0)
    outside = y[..., : x.left].sum(-1, keepdims=True) + y[..., x.right :].sum(-1, keepdims=True)
    return mx.concatenate([y[..., x.left : x.right], outside], axis=-1)


@dataclass
class Reply:
    law: mx.array
    last: mx.array
    sample: dict


def suffix(net, x, bank, query, ending, inspect=False):
    m = len(query) + len(ending)
    tokens = mx.array([*query.tolist(), *ending.tolist()], dtype=mx.int32)
    check(len(query) > 0 and len(ending) > 0 and len(x.ids) == bank[0].offset)
    mask = causal(len(x.ids), m)
    h = net.model.embed_tokens(tokens[None])
    all_layers = []
    sample = {}
    for i, (layer, c) in enumerate(zip(net.layers, bank, strict=True)):
        q, k = project(layer, h, c)
        a = layer.self_attn
        z = response(q, k, a.scale, x, len(query), mask)
        if inspect and i in SAMPLED:
            ix = mx.array(list(SUBSET), mx.int32)
            sample[i] = (q[ix], k[ix // (HEADS // a.n_kv_heads)], a.scale)
        all_layers.append(z)
        h = layer(h, mask, c)
        if (i + 1) % 6 == 0:
            mx.eval(h, *all_layers[-6:])
    last = net.model.norm(h)[0]
    final = mx.stack(all_layers)
    mx.eval(last, final, *(t for q, k, _ in sample.values() for t in (q, k)))
    check(final.shape == (LAYERS, 2, HEADS, len(x.token) + 1))
    return Reply(final, last, sample)


def canonical(z):
    return (1 - MIX) * z / z.sum(-1, keepdims=True) + MIX / z.shape[-1]


def fields(actual, neutral):
    """Four bands of consecutive layers. Form each path before averaging any head."""
    check(actual.shape == neutral.shape and actual.shape[:3] == (LAYERS, 2, HEADS))
    pooled = []
    for j in range(0, LAYERS, LAYERS // BANDS):
        a, b = (z[j : j + LAYERS // BANDS] for z in (actual, neutral))
        x, y = canonical(a), canonical(b)
        hi = mx.maximum(x, y)
        d = [a, b, mx.maximum(a - b, 0.0), (x - y) * (mx.log(x) - mx.log(y))]
        # Use the known midpoint recurrence to evaluate a 16-interval dyadic grid.
        axis = [y, x]
        high = hi
        for n in (2, 4, 8, 16):
            path = [axis[0]]
            for lft, right in zip(axis[:-1], axis[1:], strict=True):
                pair = mx.sqrt(lft * right)
                z = pair / pair.sum(-1, keepdims=True)
                path.extend([z, right])
                high = mx.maximum(high, z)
            axis = path
            if n != 8:
                d.append(high - hi)
        d.append((sum(axis[1:-1]) + (x + y) * 0.5) / K)
        z = mx.stack([v.mean(axis=(0, 2)) for v in d], axis=-1)
        mx.eval(z)
        pooled.append(z)
    result = mx.stack(pooled, axis=0).transpose(2, 0, 1, 3)
    check(result.shape == (actual.shape[-1], BANDS, 2, len(TERMS)))
    mx.eval(result)
    return result


def reduce(x, channels):
    t = tensor(channels)
    check(np.isfinite(t).all() and (t >= 0).all())
    check((t[..., 4] <= t[..., 5] + 1e-8).all() and (t[..., 5] <= t[..., 6] + 1e-8).all())
    area = t.astype(float).sum(axis=0)
    check(np.max(abs(area[..., [0, 1, 7]] - 1)) < 5e-5)
    y = words(x.token, t)
    check(len(y) == x.count + 1)
    return y
