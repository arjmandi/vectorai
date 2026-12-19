"""Carry selected suffix states to layer 28 with the full article in every block."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .elm import BASES, REFERENCE, Branch, reached, select_positions
from .folio_reader import tokens
from .vantage_data import require
from .vantage_reader import fixed, layout, observe, packed_block, project
from .vantage_vote import GROUP, LIMIT, step
from .velocity_fit import DEPTHS, GAP


def index(values):
    return mx.array(values, dtype=mx.int32)


def angles(a, prior, longest):
    """Apply the original layer's rotation to a basis vector at every local position."""
    require(a.rope.dims % 2 == 0 and not a.rope.traditional and longest > 0 and prior >= 0)
    x = mx.ones((1, 1, longest, a.rope.dims // 2), dtype=mx.float32)
    return a.rope(mx.concatenate([x, mx.zeros_like(x)], axis=-1), offset=prior)


def phase(table, offsets, prior):
    z = mx.take(table, offsets - prior, axis=2)
    return mx.split(z, 2, axis=-1)


def rotate(z, twist):
    """Per-token original offsets. The pinned fast RoPE API accepts only a scalar."""
    c, s = twist
    require(
        z.ndim == 4
        and z.shape[0] == 1
        and c.shape == s.shape == (1, 1, z.shape[2], z.shape[3] // 2)
    )
    x, y = mx.split(z.astype(mx.float32), 2, axis=-1)
    return mx.concatenate([x * c - y * s, y * c + x * s], axis=-1).astype(z.dtype)


def rotations(a, prior, longest, plan):
    z = angles(a, prior, longest)
    q = phase(z, plan.queries, prior)
    return q, q if plan.keys is plan.queries else phase(z, plan.keys, prior)


def statistics(q, k, v, mask, where, scale, prior, gradient):
    """Reconstruct only the last eight attention rows for each group member."""
    query = mx.take(q[0], where, axis=1).astype(mx.float32)
    key = k[0].astype(mx.float32)
    nh, m, width = query.shape
    nk, cols, _ = key.shape
    require(nh % nk == 0 and 0 < prior < cols and m % 8 == 0 and k.shape == v.shape)
    valid = mx.take(mask, where, axis=0)
    logits = (query.reshape(nk, -1, width) @ key.swapaxes(1, 2)).reshape(nh, m, cols) * scale
    prob = mx.softmax(mx.where(valid[None], logits, -mx.inf), axis=-1, precise=True)
    s = prob[:, :, prior:]
    attn = mx.sum(s, axis=(0, 1))
    if not gradient:
        return attn, None
    val = v[0].astype(mx.float32)
    out = prob.reshape(nk, -1, cols) @ val
    current = val[:, prior:]
    dist = mx.maximum(
        mx.sum(out**2, axis=-1, keepdims=True)
        + mx.sum(current**2, axis=-1)[:, None, :]
        - 2 * (out @ current.swapaxes(1, 2)),
        0,
    )
    return attn, mx.sum((s**2) * dist.reshape(nh, m, cols - prior), axis=(0, 1))


def observed_block(layer, bank, h, edges, mask, where, gradient):
    """Same operations and shapes as the packed reference, with a second branch for probes."""
    a = layer.self_attn
    x = layer.input_layernorm(h)
    n = x.shape[1]

    def unbroken(z):
        return mx.concatenate(
            [
                a.rope(z[:, :, i:j], offset=bank.offset)
                for i, j in zip(edges[:-1], edges[1:], strict=True)
            ],
            axis=2,
        )

    q = unbroken(a.q_norm(a.q_proj(x).reshape(1, n, a.n_heads, -1)).transpose(0, 2, 1, 3))
    k = unbroken(a.k_norm(a.k_proj(x).reshape(1, n, a.n_kv_heads, -1)).transpose(0, 2, 1, 3))
    v = a.v_proj(x).reshape(1, n, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
    k, v = bank.update_and_fetch(k, v)
    output = mx.fast.scaled_dot_product_attention(q, k, v, scale=a.scale, mask=mask)
    u = h + a.o_proj(output.transpose(0, 2, 1, 3).reshape(1, n, -1))
    y = u + layer.mlp(layer.post_attention_layernorm(u))
    return y, statistics(q, k, v, mask, where, a.scale, bank.length, gradient)


@dataclass(frozen=True)
class Sparse:
    active: mx.array
    end: mx.array
    queries: mx.array
    keys: mx.array
    mask: mx.array
    mapping: mx.array | None


def sparse(prior, lengths, positions, freeze):
    require(prior > 0 and 1 <= len(lengths) == len(positions) <= GROUP)
    active = []
    end = []
    local = []
    coords = []
    for n, z in zip(lengths, positions, strict=True):
        require(n > 0 and z and sorted(set(z)) == z and z[0] >= 0 and z[-1] == n - 1)
        active.extend(len(coords) + i for i in z)
        local.extend(z)
        end.append(len(active) - 1)
        coords.extend(range(n))
    ids = index(active)
    ask = prior + index(local)
    mapping = None
    if freeze:
        # Chain [states_at_stop, updated_active], followed by a unique gather.
        restore = list(range(len(coords)))
        for j, i in enumerate(active):
            restore[i] = len(coords) + j
        mapping = index(restore)
        keys = prior + index(coords)
        lo = index(np.repeat(np.cumsum([0, *lengths[:-1]]), list(map(len, positions))).tolist())[
            :, None
        ]
        j = mx.arange(prior + len(coords))[None, :]
        mask = (j < prior) | ((j >= prior + lo) & (j <= prior + ids[:, None]))
    else:
        keys = ask
        _, mask = layout(prior, list(map(len, positions)))
    return Sparse(ids, index(end), ask, keys, mask, mapping)


def shorten(layer, bank, h, plan, frozen, spins):
    """Only active queries pay the output projection, attention read, MLP and residual."""
    a = layer.self_attn
    n = h.shape[1]
    require((frozen is None) == (plan.mapping is None))
    if frozen is None:
        x = xx = layer.input_layernorm(h)
    else:
        assembled = mx.take(mx.concatenate([frozen, h], axis=1), plan.mapping, axis=1)
        x = layer.input_layernorm(assembled)
        xx = mx.take(x, plan.active, axis=1)
    m = x.shape[1]
    q = a.q_norm(a.q_proj(xx).reshape(1, n, a.n_heads, -1)).transpose(0, 2, 1, 3)
    k = a.k_norm(a.k_proj(x).reshape(1, m, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    v = a.v_proj(x).reshape(1, m, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
    k, v = bank.update_and_fetch(rotate(k, spins[1]), v)
    z = mx.fast.scaled_dot_product_attention(
        rotate(q, spins[0]), k, v, scale=a.scale, mask=plan.mask
    )
    u = h + a.o_proj(z.transpose(0, 2, 1, 3).reshape(1, n, -1))
    return u + layer.mlp(layer.post_attention_layernorm(u))


def verdict(net, voter, states, history, d):
    pair, small = observe(net, states, history, d)
    require(np.isfinite(small).all() and all(np.isfinite(y).all() for y in pair))
    pos = DEPTHS.index(d)
    z = voter.foretell(pos, pair, small)
    return step(z, voter.params, "local_human", pos)[0], z


def prefix(net, banks, tails, requests, depth):
    """Evaluate the dense prefix once, saving only the checkpoints requested by this call."""
    require(depth == len(banks) and depth >= max([r.start for r in requests], default=0))
    n = banks[0].length
    require(all(b.offset == b.length == n and b.bias is None and not b.packed for b in banks))
    lengths = list(map(len, tails))
    edges, mask = layout(n, lengths)
    targets = set(r.start for r in requests)
    taps = set(d for r in requests for d in r.taps)
    derivatives = set(d for r in requests if r.rank == "influence" for d in r.taps)
    end = index([j - 1 for j in edges[1:]])
    where = None
    if taps:
        require(min(lengths) >= 8)
        where = index([i for j in edges[1:] for i in range(j - 8, j)])
    h = net.model.embed_tokens(tokens([i for t in tails for i in t]))
    small = []
    states = {}
    saved = {}
    probe = {}
    for d in range(1, depth + 1):
        layer, bank = net.layers[d - 1], banks[d - 1]
        if d in taps:
            h, probe[d] = observed_block(layer, bank, h, edges, mask, where, d in derivatives)
        else:
            h = packed_block(layer, bank, h, edges, mask)
        if d in targets:
            saved[d] = h
        final = mx.take(h, end, axis=1)
        if d in (depth - GAP, depth, LIMIT - GAP):
            states[d] = final[0]
        small.append(project(net, final))
    if probe:
        mx.eval([v for vs in probe.values() for v in vs if v is not None])
        probe = {
            i: tuple(np.asarray(v) if v is not None else None for v in vs)
            for i, vs in probe.items()
        }
    return saved, states, small, probe


def continue_voting(net, banks, tails, voter, rule, features):
    saved, states, small, probe = features
    d = rule.start
    history = small[:d]
    final = {j: y for j, y in states.items() if j <= d}
    require(len(banks) == LIMIT and len(history) == d)
    positions = select_positions(rule, tails, probe)
    freeze = rule.mode == "freeze"
    plan = sparse(banks[0].length, list(map(len, tails)), positions, freeze)
    spins = rotations(net.layers[d].self_attn, banks[0].length, max(map(len, tails)), plan)
    h = mx.take(saved[d], plan.active, axis=1)
    for i in range(d, LIMIT):
        h = shorten(net.layers[i], banks[i], h, plan, saved[d] if freeze else None, spins)
        z = mx.take(h, plan.end, axis=1)
        if i + 1 in (LIMIT - GAP, LIMIT):
            final[i + 1] = z[0]
        history.append(project(net, z))
    answer, score = verdict(net, voter, final, history, LIMIT)
    return answer, positions, score


def mixed(net, banks, tails, voter, rules):
    """Screening only. No timing claims for these shared branches."""
    require(len(banks) == LIMIT)
    features = prefix(net, banks, tails, rules, LIMIT)
    _, states, small, _ = features
    z, s = verdict(net, voter, states, small, LIMIT)
    yield REFERENCE, (z, None, s)
    for rule in rules:
        yield rule.name, continue_voting(net, banks, tails, voter, rule, features)


def service(net, banks, tails, voter, name):
    """One fresh input. Even the probes are computed again inside the timed boundary."""
    d = reached(name)
    require(len(banks) == d)
    if name in BASES:
        if d in (20, 24):
            _, states, small, _ = prefix(net, banks, tails, [], d)
            answer, score = verdict(net, voter, states, small, d)
            return answer, None, score
        if name == "raw28":
            # The original VANTAGE queue only exposed raw logits at full depth.
            # Make the identical packed pass but stop at 28 and project once.
            edges, mask = layout(banks[0].length, list(map(len, tails)))
            h = net.model.embed_tokens(tokens([i for t in tails for i in t]))
            for layer, bank in zip(net.layers[:d], banks, strict=True):
                h = packed_block(layer, bank, h, edges, mask)
            end = mx.take(h, index([i - 1 for i in edges[1:]]), axis=1)
            logits = project(net, end)
            mx.eval(logits)
            return np.asarray(logits).argmax(1), None, None
        original = fixed(net, banks, tails, name, voter, packed=True)
        return original, None, None
    rule = Branch.parse(name)
    features = prefix(net, banks[: rule.start], tails, [rule], rule.start)
    return continue_voting(net, banks, tails, voter, rule, features)
