"""Causal one-row derivatives. Only the response rows require a backward pass."""

import math
from dataclasses import dataclass
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from .folio_reader import prefill, tokens
from .orchid import BLOCKS, ensure


def index(values):
    return mx.array(values, dtype=mx.int32)


def project(layer, h):
    a = layer.self_attn
    x = layer.input_layernorm(h)
    length = x.shape[1]
    q = a.q_norm(a.q_proj(x).reshape(1, length, a.n_heads, -1))
    k = a.k_norm(a.k_proj(x).reshape(1, length, a.n_kv_heads, -1))
    v = a.v_proj(x).reshape(1, length, a.n_kv_heads, -1)
    return tuple(z.transpose(0, 2, 1, 3) for z in (q, k, v))


def finish(layer, h, result):
    a = layer.self_attn
    value = result.transpose(0, 2, 1, 3).reshape(h.shape[0], h.shape[1], -1)
    u = h + a.o_proj(value.astype(h.dtype))
    return u + layer.mlp(layer.post_attention_layernorm(u))


@dataclass
class Panel:
    ids: list
    prefixes: list
    offsets: list
    valid: mx.array
    labels: list
    n: int

    @property
    def shape(self):
        return (36, 32, len(self.ids), self.valid.shape[1])


def prepare(net, prefix, tails, labels):
    """The three question bodies do not depend on any response position."""
    n = len(prefix)
    marks = [len(t) - 1 for t in tails]
    count = len(marks)
    ensure(n > 0 and min(marks) > 0 and count >= 1 and labels)
    start = clock()
    bank = prefill(net, prefix)
    memory = clock() - start
    edges = [0, *np.cumsum(marks).tolist()]
    lo = index(np.repeat(edges[:-1], marks).tolist())[:, None]
    col = mx.arange(n + edges[-1])[None, :]
    allow = (col < n) | ((col >= n + lo) & (col <= n + mx.arange(edges[-1])[:, None]))
    h = net.model.embed_tokens(tokens([i for t in tails for i in t[:-1]]))
    states = []
    for layer, b in zip(net.layers, bank, strict=True):
        a = layer.self_attn

        def twist(z, a=a):
            return mx.concatenate(
                [
                    a.rope(z[:, :, i:j], offset=n)
                    for i, j in zip(edges[:-1], edges[1:], strict=True)
                ],
                axis=2,
            )

        q, k, v = project(layer, h)
        k, v = b.update_and_fetch(twist(k), v)
        states.append((k[0], v[0]))
        if len(states) < len(bank):
            out = mx.fast.scaled_dot_product_attention(twist(q), k, v, scale=a.scale, mask=allow)
            h = finish(layer, h, out)
    valid = (col < n) | (
        (col >= n + index(edges[:-1])[:, None]) & (col < n + index(edges[1:])[:, None])
    )
    valid = mx.concatenate([valid, mx.eye(count, dtype=mx.bool_)], axis=1)
    mx.eval(states, valid)
    panel = Panel([t[-1] for t in tails], states, [n + m for m in marks], valid, labels, n)
    return panel, memory, clock() - start - memory


def rotate(z, rope, offsets):
    return mx.concatenate(
        [rope(z[:, :, j : j + 1], offset=i) for j, i in enumerate(offsets)], axis=2
    )


def answer(net, d, bias):
    """Manual fp32 softmax for the final three positions. Return separate preference scores."""
    h = net.model.embed_tokens(tokens(d.ids))
    count = len(d.ids)
    alphas = []
    for i, (layer, (old_k, old_v)) in enumerate(zip(net.layers, d.prefixes, strict=True)):
        a = layer.self_attn
        q, k, v = project(layer, h)
        q = rotate(q, a.rope, d.offsets)[0].astype(mx.float32)
        k = mx.concatenate([old_k, rotate(k, a.rope, d.offsets)[0]], axis=1).astype(mx.float32)
        v = mx.concatenate([old_v, v[0]], axis=1).astype(mx.float32)
        heads, width = q.shape[0], q.shape[-1]
        grouped = k.shape[0]
        scores = (q.reshape(grouped, -1, width) @ k.swapaxes(1, 2)).reshape(heads, count, -1)
        alpha = mx.softmax(
            mx.where(d.valid[None], scores * a.scale + bias[i], -mx.inf), axis=-1, precise=True
        )
        alphas.append(alpha)
        out = alpha.reshape(grouped, -1, k.shape[1]) @ v
        h = finish(layer, h, out.reshape(1, heads, count, width))
    # Read a subset of the tied vocabulary with float32 accumulation.
    label = net.model.embed_tokens(index(d.labels)).astype(mx.float32)
    logits = net.model.norm(h)[0].astype(mx.float32) @ label.T
    z = logits - mx.mean(logits, axis=-1, keepdims=True)
    scores = mx.logsumexp(z, axis=-1) - math.log(len(d.labels))
    return scores, logits, mx.stack(alphas)


def field(net, d):
    def value(gate):
        result = answer(net, d, gate)
        return mx.sum(result[0]) * 32, result

    (_, reply), gradient = mx.value_and_grad(value)(mx.zeros(d.shape, mx.float32))
    gradient = gradient / 32
    mx.eval(reply, gradient)
    return (*reply, gradient)


def direct(net, d, selection, gap):
    """Fresh gates at every layer on the joint (nonlinear) last-position computation."""
    changes = mx.concatenate([mx.array(selection.astype("f")), mx.zeros(d.shape[-1] - d.n)])
    bias = mx.broadcast_to(gap * changes, d.shape)
    out = answer(net, d, bias)[0]
    mx.eval(out)
    return np.asarray(out)


def group(terms, masks, n):
    """Sum gates over an arbitrary set, with one column for each quotation."""
    shape = terms.shape
    return (terms[..., :n].reshape(-1, n) @ masks.T).reshape(*shape[:-1], len(masks))


def summarize(d, mask, reply):
    score, logits, alpha, gradient = reply
    valid = mx.all(mx.isfinite(alpha) & mx.isfinite(gradient))
    norm = mx.max(mx.abs(mx.sum(alpha, axis=-1) - 1))
    shift = mx.max(mx.abs(mx.sum(gradient, axis=-1)))
    blocked = mx.max(mx.where(d.valid[None, None], 0, mx.abs(gradient) + alpha))
    # All reductions are performed on device before releasing the full field.
    x = mx.array(mask.astype("f"))
    p = group(alpha, x, d.n)
    g = group(gradient, x, d.n)
    local = group(mx.abs(gradient), x, d.n)
    levels = []
    for a, b in zip(BLOCKS[:-1], BLOCKS[1:], strict=True):
        r = p[a:b]
        c = g[a:b]
        norm1 = local[a:b]
        s = mx.abs(c)
        half = c / (1 - 0.5 * r)
        deep = c / (1 - 0.95 * r)
        axes = (0, 1)
        levels.append(
            mx.stack(
                [
                    mx.mean(r, axes),
                    mx.mean(r * r, axes),
                    mx.max(r, axis=axes),
                    mx.sum(c, axes),
                    mx.sum(s, axes),
                    mx.sum(norm1, axes),
                    mx.sum(c * c, axes),
                    mx.max(s, axis=axes),
                    mx.sum(half, axes),
                    mx.sum(mx.abs(half), axes),
                    mx.sum(deep, axes),
                    mx.sum(mx.abs(deep), axes),
                ],
                axis=-1,
            )
        )
    obs = mx.stack(levels, axis=2).transpose(1, 0, 2, 3)
    mx.eval(valid, norm, shift, blocked, obs, score, logits)
    ensure(bool(valid.item()) and blocked.item() == 0)
    z = dict(features=np.asarray(obs), score=np.asarray(score), logits=np.asarray(logits))
    ensure(all(np.isfinite(u).all() for u in z.values()))
    return z, dict(
        norm=float(norm.item()), gauge=float(shift.item()), forbidden=float(blocked.item())
    )
