"""After all decisions, compare story fields at queries from the unmodified reader."""

import mlx.core as mx
import numpy as np

from .folio_fit import f32, tr
from .folio_reader import internal_query, tokens

MEASURES = ("log_mass", "mass_rate", "response", "rate", "joint", "joint_rate")


def sample_tail(n, limit):
    if min(n, limit) < 1 or (limit == 1 and n > 1):
        raise ValueError("A nontrivial suffix needs at least two samples")
    m = min(n, limit)
    return [0] if m == 1 else [(n - 1) * j // (m - 1) for j in range(m)]


def moments(x, v, bias=None):
    """Scores x exclude the fixed bias because query scaling leaves log multiplicities alone."""
    y = x if bias is None else x + bias[:, None, :]
    z = mx.logsumexp(y, axis=2, keepdims=True)
    p = mx.softmax(y, axis=2)
    a = (p * x).sum(2, keepdims=True)
    return z, a, p @ v, (p * (x - a)) @ v


def combine(doc, ask):
    z, m, y, d = doc
    r, s, u, g = ask
    t = mx.sigmoid(z - r)
    return (*doc, t * y + (1.0 - t) * u, t * d + (1.0 - t) * g + t * (1.0 - t) * (m - s) * (y - u))


def request_view(layer, h, n, limit):
    """Extract rotating suffix keys and their eligibility at the original query states."""
    a = layer.self_attn
    size = h.shape[1]
    sel = mx.array(sample_tail(size, limit), dtype=mx.int32)
    q = mx.take(internal_query(layer, h, n), sel, axis=1)
    g = a.n_kv_heads
    h0 = layer.input_layernorm(h)
    key = a.k_norm(a.k_proj(h0).reshape(1, size, g, -1))
    v = a.v_proj(h0).reshape(1, size, g, -1).transpose(0, 2, 1, 3)
    k = a.rope(key.transpose(0, 2, 1, 3), offset=n)
    q = f32(q.reshape(g, -1, q.shape[-1])) * a.scale
    scores = q @ tr(f32(k[0]))
    keep = mx.tile(sel, a.n_heads // g)
    eligible = mx.arange(size)[None, :] <= keep[:, None]
    # Use a finite negative offset only for softmax, never multiply -inf by zero.
    hidden = mx.where(eligible[None, :, :], 0.0, -mx.inf)
    ask = moments(scores, f32(v[0]), None) if size == 1 else masked(scores, f32(v[0]), hidden)
    return q, ask


def masked(scores, v, hidden):
    u = scores + hidden
    p = mx.softmax(u, axis=2)
    a = (p * scores).sum(2, keepdims=True)
    return mx.logsumexp(u, axis=2, keepdims=True), a, p @ v, (p * (scores - a)) @ v


def evaluate_bank(q, ask, bank):
    k, v = bank.unpack()
    return combine(moments(q @ tr(f32(k)), f32(v), bank.bias), ask)


def loss(original, estimate):
    numerators = [mx.sum((x - y) ** 2) for x, y in zip(original, estimate, strict=True)]
    return mx.stack(numerators)


def evidence(net, memory, tail, limit=12):
    """Use one full-model trajectory. Skip the blank and exact native control."""
    names = [k for k in memory if k not in ("native", "blank")]
    full = memory["full"]
    h = net.model.embed_tokens(tokens(tail))
    rows = []
    for i, (layer, b) in enumerate(zip(net.layers, full, strict=True)):
        q, ask = request_view(layer, h, b.offset, limit)
        observed = evaluate_bank(q, ask, b)
        energy = mx.stack([mx.sum(x * x) for x in observed])
        mx.eval(observed, energy)
        count = q.shape[0] * q.shape[1]
        scores = []
        for tag in names:
            if tag == "full":
                scores.append(mx.zeros(len(MEASURES), dtype=mx.float32))
            else:
                scores.append(loss(observed, evaluate_bank(q, ask, memory[tag][i])))
        values = mx.stack([energy, *scores])
        h = layer(h, b.mask(len(tail), 1), b)
        mx.eval(values, h)
        z = np.array(values).astype(float)
        if not np.all(np.isfinite(z)) or np.any(z < 0):
            raise ArithmeticError("Invalid local diagnostic")
        for tag, each in zip(names, z[1:], strict=True):
            row = dict(name=tag, layer=i, n=count)
            row.update(dict(zip(MEASURES, each.tolist(), strict=True)))
            row.update({s + "_norm": x for s, x in zip(MEASURES, z[0].tolist(), strict=True)})
            rows.append(row)
    return rows
