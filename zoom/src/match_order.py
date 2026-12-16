"""Place all nonpadding attention summands at group-independent indices."""

from dataclasses import dataclass

import mlx.core as mx

from .folio_reader import letter_logits, tokens
from .match_pack import mix
from .spine_read import mask


@dataclass(frozen=True)
class Layout:
    suffix_first: bool
    wide: bool

    @property
    def name(self):
        return ("front" if self.suffix_first else "back") + ("32" if self.wide else "16")


DEFAULT = Layout(False, False)
LAYOUTS = tuple(Layout(order, wide) for order in [False, True] for wide in [False, True])


def front_mask(bank, active, prior, repeats):
    """The causal triangle describes the leading suffix. The prefix is always visible."""
    if min(active, repeats) < 1 or prior < 0:
        raise ValueError("Check suffix positions")
    heads = bank.key.shape[0]
    visible = mx.arange(prior + active)[None, :] <= prior + mx.arange(active)[:, None]
    left = mx.where(visible, 0.0, -mx.inf)
    if bank.bias is None:
        right = mx.zeros((1, bank.length), dtype=mx.float32)
    else:
        right = mx.repeat(bank.bias, repeats, axis=0)
    n = 1 if bank.bias is None else heads * repeats
    return mx.concatenate(
        [
            mx.broadcast_to(left, (n, active, prior + active)),
            mx.broadcast_to(right[:, None, :], (n, active, bank.length)),
        ],
        axis=2,
    )[None].astype(bank.key.dtype)


def attention(cache, q, k, v, scale, layout):
    if layout == DEFAULT:
        return mix(cache, q, k, v, scale)
    n = len(cache.sizes)
    a, d = q.shape[-2:]
    g, rem = divmod(q.shape[1], n)
    prior = k.shape[2] - a
    if (
        q.shape[0] != 1
        or k.shape != v.shape
        or k.shape[:2] != (1, n)
        or k.shape[3] != d
        or prior < 0
        or g < 1
        or a < 1
        or rem
        or not isinstance(layout, Layout)
    ):
        raise ValueError("Incorrect attention group dimensions or layout")
    if cache.order is not None:
        q = mx.take(q.reshape(1, n, g, a, d), cache.order, axis=1).reshape(q.shape)
        k = mx.take(k, cache.order, axis=1)
        v = mx.take(v, cache.order, axis=1)
    parts = []
    j = 0
    for b, indices in zip(cache.blocks, cache.groups, strict=True):
        end = j + len(indices)
        x = q[:, j * g : end * g]
        if layout.suffix_first:
            keys = mx.concatenate([k[:, j:end], b.key[None]], axis=2)
            values = mx.concatenate([v[:, j:end], b.value[None]], axis=2)
            bias = front_mask(b, a, prior, g)
        else:
            keys, values = b.update_and_fetch(k[:, j:end], v[:, j:end])
            bias = mask(b, a, prior, g)
        if layout.wide:
            x, keys, values = (u.astype(mx.float32) for u in (x, keys, values))
            if isinstance(bias, mx.array) and bias.dtype != mx.bool_:
                bias = bias.astype(mx.float32)
        parts.append(mx.fast.scaled_dot_product_attention(x, keys, values, scale=scale, mask=bias))
        j = end
    y = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    if cache.inverse is not None:
        y = mx.take(y.reshape(1, n, g, a, d), cache.inverse, axis=1).reshape(y.shape)
    return y


def inputs(layer, h, offset):
    att = layer.self_attn
    x = layer.input_layernorm(h)
    a = h.shape[1]
    q = att.q_norm(att.q_proj(x).reshape(1, a, att.n_heads, -1)).transpose(0, 2, 1, 3)
    k = att.k_norm(att.k_proj(x).reshape(1, a, att.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    v = att.v_proj(x).reshape(1, a, att.n_kv_heads, -1).transpose(0, 2, 1, 3)
    return att.rope(q, offset=offset), att.rope(k, offset=offset), v, att.scale


def advance(layer, h, z):
    out = z.astype(h.dtype).transpose(0, 2, 1, 3).reshape(1, h.shape[1], -1)
    r = h + layer.self_attn.o_proj(out)
    return r + layer.mlp(layer.post_attention_layernorm(r))


def read(net, banks, ids, layout, first=32):
    if len(banks) != len(net.layers) or not ids:
        raise ValueError("Missing query or layer")
    h = net.model.embed_tokens(tokens(ids))
    for layer, b in zip(net.layers, banks, strict=True):
        h = advance(layer, h, attention(b, *inputs(layer, h, b.offset), layout))
    return letter_logits(net, net.model.norm(h[:, -1:]), first)
