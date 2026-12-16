"""Diagnostic on the first attention block. No answer choices are graded."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .folio_cache import Bank
from .folio_fit import Fit, addresses, f32, rankings, take, tr
from .folio_local import sample_tail
from .folio_reader import sample_positions, tokens
from .orbit_fit import Correction, angular, project, synthesize, transport


@dataclass(frozen=True)
class Case:
    bank: Bank
    correction: Correction | None = None
    penalty: np.ndarray | None = None
    compared: bool = False


def query(att, h):
    n = h.shape[1]
    return att.q_norm(att.q_proj(h).reshape(1, n, att.n_heads, -1)).transpose(0, 2, 1, 3)


def kv(att, h, start):
    n = h.shape[1]
    head = att.n_kv_heads
    k = att.k_norm(att.k_proj(h).reshape(1, n, head, -1))
    v = att.v_proj(h).reshape(1, n, head, -1).transpose(0, 2, 1, 3)
    return att.rope(k.transpose(0, 2, 1, 3), offset=start)[0], v[0]


def activate(model, ids):
    return model.layers[0].input_layernorm(model.model.embed_tokens(tokens(ids)))


def original(model, ids, chunk=512):
    att = model.layers[0].self_attn
    pairs = []
    for i in range(0, len(ids), chunk):
        pair = kv(att, activate(model, ids[i : i + chunk]), i)
        mx.eval(*pair)
        pairs.append(pair)
    full = Bank(len(ids), *(mx.concatenate(x, axis=1) for x in zip(*pairs, strict=True)))
    mx.eval(*full.arrays())
    return full


def prototypes(model, ids, offset, count, front=16):
    pos = sample_positions(len(ids), count, front)
    h = activate(model, [ids[j] for j in pos])
    raw = query(model.layers[0].self_attn, h)[0]
    mx.eval(raw)
    return raw, [offset + i for i in pos]


def select_guard(bank, count=64):
    key, _ = bank.interior()
    pos = sample_positions(key.shape[1], count, front=0)
    return mx.take(key, mx.array(pos, dtype=mx.int32), axis=1)


def build(model, book, count=384, size=192, step=0.5, guard=64, tile=128):
    full = original(model, book.prefix)
    n = full.offset
    k, v = full.interior()
    keyed = addresses("keydiff", k, size, rankings("keydiff", k))
    ref = select_guard(full, guard)
    memories = {
        "full": Case(full),
        "keydiff": Case(full.replace(take(k, keyed), take(v, keyed), None)),
    }
    heads = full.key.shape[0]
    for ids, start, temp in [(book.prefix, 0, "source"), (book.repeat, n, "repeat")]:
        raw, old = prototypes(model, ids, start, count)
        for tag, positions in [(temp, old), (temp + "_future", None)]:
            q = transport(raw, heads, n, positions)
            j = addresses("peak", k, size, rankings("peak", k, q, tile))
            mx.eval(j)
            for fit in ("raw", "response", "slope", "pair"):
                bank = synthesize(q, full, j, Fit(fit, step=step), tile)
                mx.eval(*bank.arrays())
                memories[tag + "_" + fit] = Case(bank)
            if tag != "source_future":
                continue
            parent = memories["source_future_slope"].bank
            for h in (0.0, step):
                scores = []
                for how in ("drop", "fold", "query", "paired"):
                    if h and how == "drop":
                        continue
                    key = how + ("_slope" if h else "")
                    flat, corr, pen = project(q, parent, ref, how, step=h)
                    if pen is not None:
                        scores.append(pen)
                    mx.eval(*flat.arrays())
                    memories[key] = Case(flat, corr, pen, True)
                if (np.diff(np.stack(scores), axis=0) > 1e-8).any():
                    raise ArithmeticError("Penalized objective increased")
    return memories


def question(model, tail, offset, limit=12):
    a = model.layers[0].self_attn
    h = activate(model, tail)
    pos = mx.array(sample_tail(len(tail), limit), dtype=mx.int32)
    k, v = kv(a, h, offset)
    q = a.rope(query(a, h), offset=offset)[0]
    q = mx.take(q, pos, axis=1).reshape(a.n_kv_heads, -1, k.shape[2])
    last = mx.tile(pos, a.n_heads // a.n_kv_heads)
    mx.eval(q, k, v, last)
    return q, k, v, last


def joint(case, q, k, v, last):
    """Output at the actual query and derivative in its original rotary tangent direction."""
    book, adjust = case.bank, case.correction
    if book.packed or q.shape[1] != len(last):
        raise ValueError("Invalid attention inputs")
    d = angular(q)
    if adjust is not None:
        q = adjust.queries(q)
        d = d + adjust.v * ((d * adjust.u).sum(-1, keepdims=True) * adjust.left)
        k = adjust.keys(k)
    x = tr(f32(mx.concatenate([book.key, k], axis=1))) * k.shape[-1] ** -0.5
    values = f32(mx.concatenate([book.value, v], axis=1))
    scores, g = f32(q) @ x, d @ x
    if book.bias is not None:
        bias = mx.concatenate([book.bias, mx.zeros(k.shape[:2], dtype=mx.float32)], axis=1)
        scores = scores + bias[:, None, :]
    allowed = mx.arange(values.shape[1])[None, :] <= book.length + last[:, None]
    w = mx.softmax(mx.where(allowed[None], scores, -mx.inf), axis=-1)
    dw = w * (g - (g * w).sum(-1, keepdims=True))
    return w @ values, dw @ values, scores, g, allowed


def sq(x):
    return (x * x).sum(axis=(1, 2))


def loss(ref, test):
    return [sq(ref[i] - test[i]) for i in range(2)]


def effect(parent, test):
    if parent[2].shape != test[2].shape:
        raise ValueError("Key identities must agree")
    mask = parent[-1][None]
    count = mask.sum(-1, keepdims=True)

    def variance(x):
        t = mx.where(mask, x, 0.0)
        diff = t - mx.where(mask, t.sum(-1, keepdims=True) / count, 0.0)
        return ((diff * diff).sum(-1, keepdims=True) / count).sum(axis=(1, 2))

    return loss(parent, test) + [variance(test[i] - parent[i]) for i in (2, 3)]


FIELDS = (
    "norm",
    "norm_rate",
    "error",
    "error_rate",
    "parent",
    "parent_rate",
    "extra",
    "extra_rate",
    "centered",
    "centered_rate",
)


def evaluate(model, article, mem, tails):
    full = mem["full"].bank
    heads = full.key.shape[0]
    stat = np.zeros((len(mem), len(FIELDS), heads))
    count = 0
    for tail in tails:
        state = question(model, tail, full.offset)
        count += state[0].shape[1]
        ref = joint(mem["full"], *state)
        parent = joint(mem["source_future_slope"], *state)
        norms = [sq(x) for x in (*ref[:2], *parent[:2])]
        mx.eval(norms, parent)
        for i, (name, case) in enumerate(mem.items()):
            if name == "full":
                obs = ref
            elif name == "source_future_slope":
                obs = parent
            else:
                obs = joint(case, *state)
            row = norms[:2] + loss(ref, obs) + norms[2:]
            row += effect(parent, obs) if case.compared else [mx.zeros_like(norms[0])] * 4
            stat[i] += np.array(mx.stack(row), dtype=float)
    if not np.isfinite(stat).all() or np.min(stat) < 0.0 or count == 0:
        raise ArithmeticError("Invalid numerical observation")
    rows = []
    for (name, t), scores in zip(mem.items(), stat, strict=True):
        for h in range(heads):
            r = dict(
                article=article,
                head=h,
                method=name,
                kept=t.bank.length,
                n=count,
                asks=len(tails),
                bytes=t.bank.size + (0 if t.correction is None else t.correction.size),
                penalty="" if t.penalty is None else float(t.penalty[h]),
            )
            for j, field in enumerate(FIELDS):
                r[field] = scores[j, h] if j < 6 or t.compared else ""
            rows.append(r)
    return rows
