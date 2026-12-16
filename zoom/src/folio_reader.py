"""Read the same story under independent requests, using frozen Qwen3 modules."""

import mlx.core as mx

from .folio_cache import Bank
from .folio_mask import causal


def tokens(ids):
    if not ids:
        raise ValueError("Empty token sequence")
    return mx.array([ids], dtype=mx.int32)


def letter_logits(net, h, first=32):
    """Use only the last position. Retain the model's original projection and precision."""
    if not net.args.tie_word_embeddings:
        raise ValueError("This reader expects Qwen3's tied word table")
    z = net.model.embed_tokens.as_linear(h[:, -1:, :])
    return z[0, 0, first : first + 4].astype(mx.float32)


def freeze(cache, length):
    memories = []
    for c in cache:
        key, value = c.state
        if key.shape[2] != length or c.offset != length or key.shape[0] != 1:
            raise ValueError("Partial cache")
        b = Bank(length, mx.contiguous(key[0]), mx.contiguous(value[0]))
        memories.append(b)
    mx.eval([v for b in memories for v in b.arrays()])
    return memories


def restore(banks):
    from mlx_lm.models.cache import KVCache

    cache = []
    for b in banks:
        if b.packed or b.bias is not None or b.length != b.offset:
            raise ValueError("Restoring a dense native cache requires all unweighted entries")
        c = KVCache()
        c.state = (b.key[None], b.value[None])
        cache.append(c)
    return cache


def prefill(net, ids, chunk=512):
    from mlx_lm.models.cache import make_prompt_cache

    if not ids or chunk < 1:
        raise ValueError("Invalid prefill")
    native = make_prompt_cache(net)
    for start in range(0, len(ids), chunk):
        part = ids[start : start + chunk]
        net.model(tokens(part), mask=causal(start, len(part)), cache=native)
        mx.eval([c.state for c in native])
    return freeze(native, len(ids))


def read(net, banks, ids, first=32):
    """No mutable cache is shared across requests. Masks can be different in every layer."""
    if len(banks) != len(net.layers):
        raise ValueError("A layer is missing")
    heads, rest = divmod(net.args.num_attention_heads, net.args.num_key_value_heads)
    if rest:
        raise ValueError("Invalid head grouping")
    h = net.model.embed_tokens(tokens(ids))
    masks = {}
    for layer, bank in zip(net.layers, banks, strict=True):
        if bank.bias is None:
            if bank.length not in masks:
                masks[bank.length] = causal(bank.length, len(ids))
            mask = masks[bank.length]
        else:
            mask = bank.mask(len(ids), heads)
        h = layer(h, mask, bank)
    return letter_logits(net, net.model.norm(h), first)


def sample_positions(length, count, front=16):
    if not (1 <= count <= length and 0 <= front <= count):
        raise ValueError("Invalid sample")
    n = count - front
    return list(range(front)) + [
        front + ((2 * i + 1) * (length - front)) // (2 * n) for i in range(n)
    ]


def internal_query(layer, h, offset):
    """The extra projection for the writer is charged as part of the calibration pass."""
    a = layer.self_attn
    x = layer.input_layernorm(h)
    q = a.q_proj(x)
    q = a.q_norm(q.reshape(1, h.shape[1], a.n_heads, -1))
    return a.rope(q.transpose(0, 2, 1, 3), offset=offset)[0]


def calibrate(net, banks, ids, count, chunk=512, front=16):
    """Collect off-policy probes in native layers, using the document-only repeat sequence."""
    pos = sample_positions(len(ids), count, front)
    if not banks or len(net.layers) != len(banks) or chunk <= 0:
        raise ValueError("Incomplete prefix or invalid step")
    data = [[] for _ in banks]
    start = banks[0].offset
    native = restore(banks)
    for i in range(0, len(ids), chunk):
        local = [j - i for j in pos if i <= j < i + chunk]
        part = ids[i : i + chunk]
        h = net.model.embed_tokens(tokens(part))
        mask = causal(start + i, len(part))
        for layer, c, buf in zip(net.layers, native, data, strict=True):
            if c.offset != start + i:
                raise ValueError("Incorrect absolute positions")
            if local:
                q = internal_query(layer, h, start + i)
                sample = mx.take(q, mx.array(local, dtype=mx.int32), axis=1)
                buf.append(sample)
            h = layer(h, mask, c)
        mx.eval([c.state for c in native], [a[-1] for a in data] if local else [])
    del native
    out = []
    for buf in data:
        rows = mx.concatenate(buf, axis=1)
        if rows.shape[:2] != (net.args.num_attention_heads, count):
            raise ValueError("Missing GQA queries")
        out.append(rows.reshape(net.args.num_key_value_heads, -1, rows.shape[-1]))
    mx.eval(out)
    return out


def dense_reference(net, banks, ids, first=32):
    """Independent stock model with a fresh mutable cache, used for validation."""
    c = restore(banks)
    z = net(tokens(ids), mask=causal(c[0].offset, len(ids)), cache=c)
    return z[0, -1, first : first + 4].astype(mx.float32)
