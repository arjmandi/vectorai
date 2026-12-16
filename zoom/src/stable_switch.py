"""Change dispatch sizes in a short prefill without adding a word or key."""

from collections import Counter
from contextlib import contextmanager
from itertools import product
from unittest.mock import patch

import mlx.core as mx
from mlx_lm.models import qwen3

from .stable_read import bits, counts

SIZES = (*range(1, 17), 18, 24, 31, 32, 33, 40, 48, 54, 64)
AXES = ("input", "mix", "output", "mlp")
SUBSETS = tuple(
    tuple(name for name, active in zip(AXES[:3], flags, strict=True) if active)
    for flags in product((False, True), repeat=3)
) + (("mlp",), AXES)


def extend(x, width):
    """Only add independent rows before a rowwise map. Cropping is the caller's duty."""
    gap = width - x.shape[-2]
    if gap < 1 or x.ndim not in (3, 4):
        raise ValueError("Check number of added rows")
    tail = mx.zeros((*x.shape[:-2], gap, x.shape[-1]), dtype=x.dtype)
    return mx.concatenate([x, tail], axis=-2)


def visibility(keys, n, width):
    if not 1 <= n <= keys or width <= n:
        raise ValueError("Invalid attention sizes")
    # Only the first n rows matter. Each added query can see all keys.
    return mx.arange(keys)[None, :] <= (keys - n) + mx.arange(width)[:, None]


def groups(net):
    look = {}
    kind = type(net.layers[0].self_attn.q_proj)
    for layer in net.layers:
        att = layer.self_attn
        mlp = layer.mlp
        for group, blocks in (
            ("input", (att.q_proj, att.k_proj, att.v_proj)),
            ("output", (att.o_proj,)),
            ("mlp", (mlp.gate_proj, mlp.up_proj, mlp.down_proj)),
        ):
            for block in blocks:
                if type(block) is not kind or id(block) in look:
                    raise TypeError("Expected distinct linear projections")
                look[id(block)] = group
    return kind, look


@contextmanager
def dispatch(net, parts, n=6, width=16):
    """Alter only the n-row prefill call. Record actual projection and mixing counts."""
    if len(set(parts)) != len(parts) or not set(parts) <= set(AXES) or not 1 < n < width:
        raise ValueError("Unplanned change")
    tally = Counter()
    seen = Counter()
    kind, lookup = groups(net)
    old = kind.__call__
    mix = qwen3.scaled_dot_product_attention

    def linear(module, x):
        if id(module) not in lookup or x.ndim != 3 or x.shape[1] != n:
            return old(module, x)
        name = lookup[id(module)]
        seen[name] += 1
        if name not in parts:
            return old(module, x)
        tally[name] += 1
        return old(module, extend(x, width))[:, :n]

    def attention(queries, keys, values, cache, scale, mask):
        if queries.shape[-2] == n:
            seen["mix"] += 1
            if "mix" in parts:
                tally["mix"] += 1
                allowed = visibility(keys.shape[-2], n, width)
                if (
                    mask is None
                    or isinstance(mask, str)
                    or not bool(mx.array_equal(mask, allowed[:n]))
                ):
                    raise ValueError("Original call must give the same explicit mask")
                return mix(extend(queries, width), keys, values, cache, scale, allowed)[:, :, :n]
        return mix(queries, keys, values, cache, scale, mask)

    with (
        patch.object(kind, "__call__", linear),
        patch.object(qwen3, "scaled_dot_product_attention", attention),
    ):
        yield tally
    expected = Counter({k: len(net.layers) * a for k, a in zip(AXES, (3, 1, 1, 3), strict=True)})
    if seen != expected or tally != {k: expected[k] for k in parts}:
        raise ArithmeticError(f"Incorrect intervention counts {seen}, {tally}")


def projections(net, ids, offset):
    """Positionwise part of the very first layer. No attention has yet taken place."""
    if not ids or offset < 0:
        raise ValueError("Invalid projection input")
    first = net.layers[0]
    h = first.input_layernorm(net.model.embed_tokens(mx.array(ids)[None]))
    a = first.self_attn
    q, k, v = a.q_proj(h), a.k_proj(h), a.v_proj(h)

    def rotate(x, heads, norm):
        body = norm(x.reshape(1, len(ids), heads, -1)).transpose(0, 2, 1, 3)
        return a.rope(body, offset=offset).transpose(0, 2, 1, 3).reshape(x.shape)

    rows = (h, q, k, v, rotate(q, a.n_heads, a.q_norm), rotate(k, a.n_kv_heads, a.k_norm))
    mx.eval(rows)
    return dict(
        zip(
            ("norm", "query", "key", "value", "rot_query", "rot_key"),
            (bits(z[0]) for z in rows),
            strict=True,
        )
    )


def scan(net, ids, sizes=SIZES):
    maximum = max(sizes)
    if maximum > len(ids) or min(sizes) < 1:
        raise ValueError("Insufficient input")
    ref = projections(net, ids[-maximum:], len(ids) - maximum)
    for n in sizes:
        here = projections(net, ids[-n:], len(ids) - n)
        yield {"size": n, **{name: counts(ref[name][-n:], value) for name, value in here.items()}}
