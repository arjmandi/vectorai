"""Prepare at the chosen depth and keep independent suffixes isolated in a shared queue."""

import mlx.core as mx
import numpy as np

from .folio_call import native_read
from .folio_mask import causal
from .folio_reader import freeze, letter_logits, tokens
from .spine_state import normalize
from .vantage_data import require
from .vantage_vote import AT, EARLY, FIXED, GROUP, LIMIT, QUEUED, step
from .velocity_fit import DEPTHS, GAP
from .velocity_trace import limited


def prepare(net, ids, depth, chunk=512):
    from mlx_lm.models.cache import make_prompt_cache

    require(depth in (LIMIT, 36) and len(net.layers) == 36 and chunk > 0 and ids)
    cache = make_prompt_cache(net)[:depth]
    for i in range(0, len(ids), chunk):
        part = ids[i : i + chunk]
        h = net.model.embed_tokens(tokens(part))
        mask = causal(i, len(part))
        for layer, c in zip(net.layers[:depth], cache, strict=True):
            h = layer(h, mask, c)
        mx.eval([c.state for c in cache])
    return freeze(cache, len(ids))


def compare(short, long):
    require(len(short) == LIMIT and len(long) == 36)
    checks = []
    total = 0
    for a, b in zip(short, long[:LIMIT], strict=True):
        require(a.length == a.offset == b.length == b.offset and a.size == b.size)
        for u, v in zip(a.arrays(), b.arrays(), strict=True):
            require(u.dtype == v.dtype and u.shape == v.shape)
            checks.append(mx.array_equal(u, v))
            total += u.size
    require(bool(mx.all(mx.stack(checks)).item()), "Common prefix values differ")
    return total


def layout(prior, lengths):
    require(1 <= len(lengths) <= GROUP and prior > 0 and all(n > 0 for n in lengths))
    edges = [0, *np.cumsum(lengths).tolist()]
    lo = mx.array(np.repeat(edges[:-1], lengths).tolist(), dtype=mx.int32)[:, None]
    j = mx.arange(prior + edges[-1])[None, :]
    valid = (j < prior) | ((j >= prior + lo) & (j <= prior + mx.arange(edges[-1])[:, None]))
    return edges, valid


def packed_block(layer, bank, h, edges, mask):
    a = layer.self_attn
    x = layer.input_layernorm(h)
    length = x.shape[1]

    def rotate(z):
        return mx.concatenate(
            [
                a.rope(z[:, :, i:j], offset=bank.offset)
                for i, j in zip(edges[:-1], edges[1:], strict=True)
            ],
            axis=2,
        )

    q = a.q_norm(a.q_proj(x).reshape(1, length, a.n_heads, -1)).transpose(0, 2, 1, 3)
    k = a.k_norm(a.k_proj(x).reshape(1, length, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    v = a.v_proj(x).reshape(1, length, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
    k, v = bank.update_and_fetch(rotate(k), v)
    attended = mx.fast.scaled_dot_product_attention(rotate(q), k, v, scale=a.scale, mask=mask)
    u = h + a.o_proj(attended.transpose(0, 2, 1, 3).reshape(1, length, -1))
    return u + layer.mlp(layer.post_attention_layernorm(u))


def project(net, h):
    # Using the same one-position calls as the serial reader avoids an extra
    # change of matrix shape at the four-letter output.
    return mx.stack([limited(net, net.model.norm(h[:, i : i + 1])) for i in range(h.shape[1])])


def observe(net, state, small, d):
    require(d == len(small) and d in DEPTHS)
    h = mx.stack([state[d], state[d - GAP]])
    pair = normalize(h, net.args.rms_norm_eps).astype(mx.float16)
    history = mx.stack(small, axis=1)
    mx.eval(pair, history)
    return tuple(np.asarray(pair)), np.asarray(history)


def fixed(net, banks, tails, name, voter, *, packed):
    require(
        (packed and name in QUEUED) or (not packed and len(tails) == 1 and name in (*FIXED, "tile"))
    )
    depth = 36 if name == "tile" else LIMIT
    require(len(banks) == depth)
    prior = banks[0].length
    if packed:
        edges, mask = layout(prior, [len(t) for t in tails])
        ix = mx.array([i - 1 for i in edges[1:]], dtype=mx.int32)
    else:
        mask = causal(prior, len(tails[0]))
    h = net.model.embed_tokens(tokens([i for t in tails for i in t]))
    state, small = {}, []
    vote = name in ("change28", "vote28")
    for d, (layer, bank) in enumerate(zip(net.layers[:depth], banks, strict=True), 1):
        if packed:
            h = packed_block(layer, bank, h, edges, mask)
        else:
            h = layer(h, mask, bank)
        if name == "vote28" or d == depth or (vote and d == depth - GAP):
            end = mx.take(h, ix, axis=1) if packed else h[:, -1:]
            if vote and d in (depth, depth - GAP):
                state[d] = end[0]
            if name == "vote28" or d == depth:
                small.append(project(net, end))
    if not vote:
        mx.eval(small[-1])
        return np.asarray(small[-1]).argmax(1)
    if name == "change28":
        require(len(small) == 1 and voter.gates["change"][AT].model.design == "pair")
        # This reader uses only the last projection, never the older scores.
        small = [mx.zeros_like(small[0])] * (depth - 1) + small
    return voter.fixed(name, *observe(net, state, small, depth))


def adaptive(net, banks, ids, name, voter):
    require(name in EARLY and len(banks) == len(net.layers) == 36)
    rule = voter.rule(name)
    eligible = DEPTHS[rule["start"] :]
    state, small = {}, []
    last = accrued = None
    h = net.model.embed_tokens(tokens(ids))
    mask = causal(banks[0].length, len(ids))
    for d, (layer, bank) in enumerate(zip(net.layers, banks, strict=True), 1):
        h = layer(h, mask, bank)
        if name == "raw":
            if d not in eligible:
                continue
            raw = limited(net, net.model.norm(h[:, -1:]))
            mx.eval(raw)
            z = np.asarray(raw).astype(float)
            selected = int(z.argmax())
            u = np.sort(z)
            score = (u[-1] - u[-2]) / voter.gates["raw"][DEPTHS.index(d)].scale
        else:
            end = h[:, -1:]
            if d in eligible or d + GAP in eligible:
                state[d] = end[0]
            if d <= DEPTHS[-1]:
                small.append(project(net, end))
            if d not in eligible:
                continue
            j = DEPTHS.index(d)
            z = voter.foretell(j, *observe(net, state, small, d))
            k, confidence, last, accrued = step(z, voter.params, name, j, last, accrued)
            selected, score = int(k[0]), float(confidence[0])
        if score >= rule["cut"]:
            return selected, d
    z = letter_logits(net, net.model.norm(h))
    mx.eval(z)
    return int(np.asarray(z).argmax()), 36


def serial(net, archives, native, tail, name, voter):
    if name == "native":
        raw = native_read(net, native, tail)
        mx.eval(raw)
        return int(np.asarray(raw).argmax()), 36
    if name in EARLY:
        return adaptive(net, archives[36], tail, name, voter)
    depth = LIMIT if name in FIXED else 36
    v = fixed(net, archives[depth], [tail], name, voter, packed=False)
    return int(v[0]), depth
