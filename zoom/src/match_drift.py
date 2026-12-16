"""Independent, unpadded reference and fixed-trajectory diagnostics. Never reads a label."""

import mlx.core as mx
import numpy as np

from .folio_local import sample_tail
from .folio_reader import letter_logits, tokens
from .match_fit import Head
from .match_order import DEFAULT, LAYOUTS, advance, attention, inputs
from .match_pack import block

NAMES = ("published", "no_pad", "one_group")


def double(x):
    return np.array(x.astype(mx.float32), dtype=np.float64)


def heads(bank):
    bank.verify()
    index = [i for group in bank.groups for i in group]
    if (bank.order is None) != (bank.inverse is None):
        raise ValueError("Incomplete permutation")
    if bank.order is None:
        if index != list(range(len(index))):
            raise ValueError("Missing permutation")
    elif bank.order.tolist() != index or bank.inverse.tolist() != list(np.argsort(index)):
        raise ValueError("Wrong permutation")
    out = [None] * len(bank.sizes)
    for indices, b in zip(bank.groups, bank.blocks, strict=True):
        for j, i in enumerate(indices):
            n = bank.sizes[i]
            w = mx.zeros((n,)) if b.bias is None else b.bias[j, :n]
            out[i] = Head(b.key[j, :n], b.value[j, :n], w)
    return out


def audit(banks, source):
    size = banks[0].sizes
    if len(size) != source.key.shape[0] or any(
        b.offset != source.offset or b.sizes != size for b in banks
    ):
        raise ValueError("Inconsistent lengths")
    expected = heads(banks[0])
    tests = []
    for bank in banks[1:]:
        actual = heads(bank)
        for a, b in zip(expected, actual, strict=True):
            for col in ("key", "value", "weight"):
                x, y = getattr(a, col), getattr(b, col)
                if x.dtype != y.dtype or x.shape != y.shape:
                    raise ValueError("Incorrect physical type")
                tests.append(mx.all(x == y))
    if not tests or not mx.all(mx.stack(tests)).item():
        raise ArithmeticError("Regrouping changed a head")
    values = mx.stack([mx.max(mx.abs(h.value)) for h in expected])
    direct = mx.max(mx.abs(source.value), axis=(1, 2))
    stats = double(mx.stack([values, direct])).T
    return [
        dict(head=i, retained=n, value_max=x, source_max=y)
        for i, (n, (x, y)) in enumerate(zip(size, stats, strict=True))
    ]


def oracle(bank, q, k, v, scale, positions):
    """One direct double evaluation per sampled position. No group, pad or mask API."""
    p = heads(bank)
    q, k, v = map(double, [q[0], k[0], v[0]])
    g, rem = divmod(q.shape[0], len(p))
    prior = k.shape[1] - q.shape[1]
    if rem or min(positions) < 0 or max(positions) >= q.shape[1] or prior < 0:
        raise ValueError("Invalid probe")
    out = np.empty((len(q), len(positions), q.shape[2]))
    for i, record in enumerate(p):
        key = double(record.key)
        value = double(record.value)
        w = double(record.weight.astype(record.key.dtype))
        for t, j in enumerate(positions):
            stop = prior + j + 1
            query = q[i * g : (i + 1) * g, j] * scale
            scores = np.hstack([query @ key.T + w, query @ k[i, :stop].T])
            numer = np.exp(scores - scores.max(1, keepdims=True))
            weights = numer / numer.sum(1, keepdims=True)
            out[i * g : (i + 1) * g, t] = weights @ np.vstack([value, v[i, :stop]])
    return out


def maximum(x):
    return float(np.max(np.abs(x)))


def log_probs(z):
    x = z - z.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def difference(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] != 4
        or y.shape != x.shape
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Missing finite scores")
    diff = x - y
    u, v = log_probs(x), log_probs(y)
    return dict(
        n=len(x),
        changed=int((x.argmax(1) != y.argmax(1)).sum()),
        unequal=int(np.any(x != y, axis=1).sum()),
        over=int((np.abs(diff).max(1) > 0.5).sum()),
        max_abs=maximum(diff),
        max_centered=maximum(diff - diff.mean(1, keepdims=True)),
        mean_abs=float(np.abs(diff).mean()),
        mean_kl=float((np.exp(u) * (u - v)).sum(1).mean()),
    )


def compare(values):
    rows = []
    for layout in LAYOUTS:
        ref = values[layout, NAMES[0]]
        for k, name in enumerate(NAMES):
            for kind, other in [("group", ref), ("precision_order", values[DEFAULT, name])]:
                if (kind == "group" and not k) or (kind != "group" and layout == DEFAULT):
                    continue
                rows.append(
                    dict(
                        layout=layout.name,
                        group=name,
                        contrast=kind,
                        **difference(other, values[layout, name]),
                    )
                )
    return rows


def layer_test(i, layer, h, banks, pos):
    args = inputs(layer, h, banks[NAMES[0]].offset)
    base = oracle(banks[NAMES[0]], *args, pos)
    rows = []
    active = None
    scale = max(1.0, maximum(base))
    for layout in LAYOUTS:
        first = None
        for name in NAMES:
            y = attention(banks[name], *args, layout)
            if name == NAMES[0] and layout == DEFAULT:
                active = advance(layer, h, y)
            z = double(y[0])
            sample = z[:, pos]
            if first is None:
                first = z
            if not np.isfinite(z).all() or not np.isfinite(base).all():
                raise ArithmeticError("Nonfinite attention output")
            rows.append(
                dict(
                    layer=i,
                    layout=layout.name,
                    group=name,
                    positions=len(pos),
                    n=sample.size,
                    target_max=maximum(base),
                    max_abs=maximum(base - sample),
                    max_scaled=maximum(base - sample) / scale,
                    error_ss=float(np.sum((base - sample) ** 2)),
                    target_ss=float(np.sum(base**2)),
                    group_max=maximum(first - z),
                    differing=int(np.count_nonzero(first != z)),
                    total=z.size,
                )
            )
    check = block(layer, h, banks[NAMES[0]])
    if not mx.all(active == check).item():
        raise ArithmeticError("Isolated block changed the default calculation")
    return active, rows


def study(net, memories, tail, expected):
    h = net.model.embed_tokens(tokens(tail))
    rows = []
    pos = sample_tail(len(tail), 12)
    for i, layer in enumerate(net.layers):
        bank = {name: memories[name][i] for name in NAMES}
        h, local = layer_test(i, layer, h, bank, pos)
        rows.extend(local)
    z = double(letter_logits(net, net.model.norm(h[:, -1:])))
    if not np.array_equal(z, expected):
        raise ArithmeticError("Diagnostic trajectory differs from original")
    return rows
