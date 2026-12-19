"""Separate causal answers from artificial external shares on the identical internal queries."""

from collections import defaultdict
from math import sqrt

import mlx.core as mx
import numpy as np

from .folio_fit import f32, tr
from .orbit_first import question
from .seam_fit import METHODS
from .seam_law import risk


def attention(bank, q, k, v, last):
    if bank.packed or q.shape[1] != len(last):
        raise ValueError("Check dimensions")
    unit = k.shape[-1] ** -0.5
    x = f32(q) @ (tr(f32(bank.key)) * unit)
    if bank.bias is not None:
        x = x + bank.bias[:, None, :]
    prefix = mx.softmax(x, axis=-1)
    mass = mx.logsumexp(x, axis=-1)
    on = f32(q) @ (tr(f32(k)) * unit)
    eligible = mx.arange(k.shape[1])[None, :] <= last[:, None]
    p = mx.softmax(mx.concatenate([x, mx.where(eligible[None], on, -mx.inf)], axis=2), axis=-1)
    share = p[:, :, bank.length :].sum(-1)
    p0, p1 = p[:, :, : bank.length], p[:, :, bank.length :]
    value = p0 @ f32(bank.value) + p1 @ f32(v)
    y = prefix @ f32(bank.value)
    mx.eval(prefix, p0, mass, value, y, share)
    return prefix, p0, mass, value, y, share


def statistics(full, mem, suffix):
    _, _, base, answer, book, share = attention(full, *suffix)
    h, p, logm, z0, y0, change = attention(mem["interior"], *suffix)
    ref = mem["interior"].value
    ratio = np.exp(np.array(logm - base, dtype=float))
    value = f32(full.value)
    center = value.mean(1, keepdims=True)
    var = ((value - center) ** 2).sum(-1).mean(1, keepdims=True)
    center, var = (np.array(a, dtype=float) for a in (center, var))
    y = np.array(book, dtype=float)

    def norm(a):
        return np.array((a * a).sum((1, 2)), dtype=float)

    common = dict(
        norm=norm(answer),
        prefix_norm=norm(book),
        outside=np.array(share.sum(1), dtype=float),
        bias=np.array(mx.abs(share - change).sum(1), dtype=float),
        ideal=risk(y, y, np.ones_like(ratio), center, var).sum(1),
    )
    result = {}
    for how, b in mem.items():
        diff = f32(b.value) - f32(ref)
        z = z0 + p @ diff
        pred = y0 + h @ diff
        future = risk(y, np.array(pred, dtype=float), ratio, center, var).sum(1)
        result[how] = dict(
            **common, error=norm(z - answer), prefix=norm(pred - book), future=future
        )
    return result


def evaluate(model, article, full, mem, tails):
    if tuple(mem) != METHODS or not tails:
        raise ValueError("Incomplete panel")
    common = mem["interior"]
    for bank in mem.values():
        if (
            bank.size != common.size
            or bank.offset != full.offset
            or bank.value.dtype != full.value.dtype
        ):
            raise ValueError("Changed precision, budget or position")
        if not (
            mx.array_equal(bank.key, common.key).item()
            and mx.array_equal(bank.bias, common.bias).item()
        ):
            raise ValueError("Unmatched keys or mass")
    total = defaultdict(float)
    count = 0
    for ids in tails:
        state = question(model, ids, full.offset)
        count += state[0].shape[1]
        rows = statistics(full, mem, state)
        for how, row in rows.items():
            for field, val in row.items():
                total[how, field] = total[how, field] + val
    if not all(np.all(np.isfinite(u) & (u >= 0)) for u in total.values()):
        raise ArithmeticError("Invalid diagnostics")
    data = []
    for how, bank in mem.items():
        for i in range(full.key.shape[0]):
            values = {
                field: float(col[i]) for (method, field), col in total.items() if method == how
            }
            data.append(
                dict(
                    article=article,
                    head=i,
                    method=how,
                    n=count,
                    asks=len(tails),
                    bytes=bank.size,
                    **values,
                )
            )
    return data


def aggregate(records):
    pairs = defaultdict(dict)
    for r in records:
        key = (r["article"], r["head"])
        book = pairs[r["method"]]
        if key in book:
            raise ValueError("Repeated comparison")
        book[key] = r
    if set(pairs) != set(METHODS):
        raise ValueError("Missing intervention")
    result = []
    for name in METHODS:
        heads = pairs[name]
        if heads.keys() != pairs["interior"].keys():
            raise ValueError("Unbalanced panel")

        def total(k, heads=heads):
            return sum(r[k] for r in heads.values())

        def wins(how, k="error", heads=heads):
            return sum(int(heads[i][k] < pairs[how][i][k]) for i in heads)

        result.append(
            dict(
                method=name,
                groups=len(heads),
                n=total("n"),
                relative=sqrt(total("error") / total("norm")),
                alone=sqrt(total("prefix") / total("prefix_norm")),
                integrated=total("future") / total("n"),
                outside=total("outside") / total("n"),
                bias=total("bias") / total("n"),
                vs_interior=wins("interior"),
                vs_story=wins("story"),
                vs_four=wins("four"),
                prior_wins=wins("story", "future"),
            )
        )
    return result
