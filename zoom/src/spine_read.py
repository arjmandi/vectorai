"""Stop some question tokens. Preserve original positions and the entire active computation."""

from dataclasses import dataclass

import mlx.core as mx

from .folio_mask import causal
from .folio_reader import letter_logits, tokens


@dataclass(frozen=True)
class Exit:
    stop: int
    mode: str
    tail: int = 1

    def __post_init__(self):
        if (
            self.stop < 1
            or self.tail < 1
            or self.mode
            not in ("early", "two_first", "two_far", "omit", "copy", "slope", "state", "two")
        ):
            raise ValueError("Check continuation")
        if self.mode in ("early", "two_first", "two_far") and self.tail != 1:
            raise ValueError("A single final token is expected")

    @property
    def learned(self):
        return self.mode in ("slope", "state", "two")


def mask(bank, active, prior, repeats):
    if min(active, repeats) < 1 or prior < 0:
        raise ValueError("Check active and previous sizes")
    if bank.bias is None:
        return causal(bank.length + prior, active)
    h, m = bank.bias.shape
    x = mx.concatenate([bank.bias, mx.zeros((h, active + prior), dtype=mx.float32)], axis=1)
    x = mx.repeat(x, repeats, axis=0)[None, :, None, :]
    if active > 1:
        allowed = mx.arange(m + prior + active)[None, :] <= m + prior + mx.arange(active)[:, None]
        x = mx.where(allowed[None, None], x, -mx.inf)
    return x.astype(bank.key.dtype)


def block(layer, h, bank, *, skip=0, stopped=None, adjust=None, first=False, renumber=False):
    """Attention for a contiguous trailing block, with optional inactive KV inputs."""
    a = layer.self_attn
    active = h.shape[1]
    if stopped is not None and (first or stopped.shape[1] != skip):
        raise ValueError("Inactive keys must fill the gap")
    if skip < 0 or (renumber and not first) or (first and active != 1):
        raise ValueError("Invalid positional policy")
    xx = layer.input_layernorm(h)
    x = xx if stopped is None else mx.concatenate([stopped, xx], axis=1)
    n = x.shape[1]
    q = a.q_norm(a.q_proj(xx).reshape(1, active, a.n_heads, -1)).transpose(0, 2, 1, 3)
    k = a.k_norm(a.k_proj(x).reshape(1, n, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    v = a.v_proj(x).reshape(1, n, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
    offset = 1 if renumber else bank.offset + skip
    q = a.rope(q, offset=offset)
    k = a.rope(k, offset=offset - (n - active))
    if adjust is not None:
        q = adjust.queries(q[0])[None]
        k = adjust.keys(k[0])[None]
    if first:
        oldk, oldv = bank.unpack()
        keys = mx.concatenate([oldk[None, :, :1, :], k], axis=2)
        values = mx.concatenate([oldv[None, :, :1, :], v], axis=2)
        bias = None
    else:
        keys, values = bank.update_and_fetch(k, v)
        bias = mask(bank, active, n - active, a.n_heads // a.n_kv_heads)
    z = mx.fast.scaled_dot_product_attention(q, keys, values, scale=a.scale, mask=bias)
    res = h + a.o_proj(z.transpose(0, 2, 1, 3).reshape(1, active, -1))
    return res + layer.mlp(layer.post_attention_layernorm(res))


def read(model, banks, ids, route, path=None, updates=None, first=32):
    """The estimator's features use only the request trajectory through the stopping depth."""
    if len(model.layers) != len(banks) or route.stop > len(banks):
        raise ValueError("Missing or unusable layers")
    if updates is None:
        updates = [None] * len(banks)
    if len(updates) != len(banks):
        raise ValueError("Missing corrections")
    if route.learned != (path is not None) or (
        path is not None and (path.method != route.mode or path.stop != route.stop)
    ):
        raise ValueError("Estimator does not match route")
    if route.mode in ("two_first", "two_far") and any(u is not None for u in updates):
        raise ValueError("First-token control expects the original boundary")
    h = model.model.embed_tokens(tokens(ids))
    prior = None
    b = max(0, len(ids) - route.tail)
    for i in range(route.stop):
        if path is not None and i == route.stop - path.gap:
            prior = h[:, :b]
        layer = model.layers[i]
        bank = banks[i]
        if updates[i] is None:
            a = layer.self_attn
            h = layer(h, bank.mask(len(ids), a.n_heads // a.n_kv_heads), bank)
        else:
            h = block(layer, h, bank, adjust=updates[i])
    if route.mode == "early" or route.stop == len(banks):
        return letter_logits(model, model.model.norm(h[:, -1:]), first)
    inactive = h[:, :b]
    act = h[:, b:]
    features = path.inputs(inactive, prior) if path is not None and b else None
    for i in range(route.stop, len(banks)):
        layer = model.layers[i]
        stopped = None
        if b and (route.mode == "copy" or features is not None):
            if i == route.stop or features is None:
                stopped = layer.input_layernorm(inactive)
            else:
                z = path.predict(i, features)
                stopped = (z * layer.input_layernorm.weight).astype(act.dtype)
        act = block(
            layer,
            act,
            banks[i],
            skip=b,
            stopped=stopped,
            adjust=updates[i],
            first=route.mode in ("two_first", "two_far"),
            renumber=route.mode == "two_first",
        )
    return letter_logits(model, model.model.norm(act[:, -1:]), first)
