"""Fuse book-local dense and sparse evidence for a critical gap, always keeping source addresses."""

import numpy as np
from scipy.ndimage import maximum_filter1d

from .contexts import deposit, diverse, interpolate, normal, profiles


def sparse_signal(ids, raw, n):
    if ids.shape != raw.shape or ids.ndim != 2 or ids.shape[1] < 2:
        raise ValueError("Invalid address forecasts")
    cols = np.clip(ids - 2, 0, n - 5)
    y = np.full((len(ids), n - 4), -30.0, dtype="f")
    np.maximum.at(y, (np.arange(len(ids))[:, None], cols), raw)
    return y


def proposal(ids, prior, n, pos, raw, count=96):
    """Use multiple sources to cover likely locations. All dense inputs are pretraining-only."""
    if raw.ndim != 3 or raw.shape != (len(ids), 5, len(pos)) or pos[0] != 2 or pos[-1] != n - 3:
        raise ValueError("Incompatible encodings")
    frames = dict(profiles(raw))
    hints = deposit(ids, prior, n)
    abscissa, base = interpolate(pos, frames["direct"])
    base = normal(base)
    joint = base + 2 * hints
    lexical = diverse(ids.clip(2, n - 3), prior, min(20, count), 0)
    dense = diverse(abscissa, base, count, 2)
    fused = diverse(abscissa, joint, count, 1)
    pool = np.column_stack([lexical, dense[:, :24], fused[:, :28], dense, fused])
    # Deduplicate the exact addresses. The second pass can select nearby windows.
    seq = np.broadcast_to(-np.arange(pool.shape[1], dtype="f"), pool.shape)
    out = diverse(pool, seq, count, 0)
    return out, frames, abscissa, hints


def learn_inputs(ids, lex, n, pos, raw, count=96):
    """Source context only. Each feature is available at query time."""
    prior = lex[:, :, 0] + 0.25 * lex[:, :, 1]
    pool, frames, densepos, hints = proposal(ids, prior, n, pos, raw, count)
    which = np.arange(len(ids))[:, None]
    loc = pool - 2
    table = [pool / n, np.log1p(n - pool), np.log1p(pool)]

    def at(x, delta=0):
        return x[which, (loc + delta).clip(0, n - 5)]

    def gather(x, extra=False):
        y = at(x)
        table.extend([y, y - x.max(1, keepdims=True), at(x, -1), at(x, 1)])
        if extra:
            for k in (3, 9, 25):
                table.append(at(maximum_filter1d(x, size=k, axis=1)))
            table.extend([at(x, -3), at(x, 3), at(x, -8), at(x, 8)])

    gather(hints, True)
    for k in [0, 1]:
        gather(sparse_signal(ids, lex[:, :, k], n), True)
    kept = []
    for name in [
        "full",
        "near",
        "left",
        "right",
        "plain",
        "direct",
        "reversed",
        "transport",
        "broad",
    ]:
        base = interpolate(pos, frames[name])[1]
        gather(base, name in ("direct", "left", "right"))
        if name == "direct":
            for mix in [1.0, 2.0, 4.0]:
                u = normal(base) + mix * hints
                table.extend([at(u), at(u) - u.max(1, keepdims=True)])
                kept.append(u)
    # Inner-product magnitude can signal that standardization inflated a weak match.
    for q in range(5):
        values = raw[:, q, :]
        table.extend(
            [
                at(interpolate(pos, values)[1]),
                np.broadcast_to(values.std(1, keepdims=True), loc.shape),
            ]
        )
    x = np.stack(table, axis=2).astype("f")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    return pool, x, (densepos, kept)


def decode(pool, logits, k, radius=2):
    if np.shape(pool) != np.shape(logits):
        raise ValueError("Expected one forecast for each candidate")
    return diverse(pool, logits, k, radius)
