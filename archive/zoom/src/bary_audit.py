"""Verify identical supports, source coordinates, weights and physically regrouped copies."""

from collections import defaultdict

import mlx.core as mx
import numpy as np

from .bary_writer import PRIMARY
from .folio_data import KEEP_LEFT, KEEP_RIGHT
from .folio_fit import f32
from .match_local import padded
from .match_pack import Ragged

COPIES = {
    "no_pad": "published",
    "one_group": "published",
    "back": "published",
    "share_thin": PRIMARY,
    "share_wide": PRIMARY,
}
BOUNDED = ("share_", "angular_", "future_share")


def check_layer(baseline, target, original, compare_bias=False, compare_value=False):
    """Report one aggregate vector. All three are dense banks after audit-only padding."""
    a, b = target, baseline
    n = mx.array(original)
    if a.key.shape != b.key.shape or a.offset != b.offset or len(original) != a.key.shape[0]:
        raise ArithmeticError("Mismatched support")
    live = mx.arange(a.length)[None, :] < n[:, None]
    left = mx.arange(a.length)[None, :] < KEEP_LEFT
    right = mx.arange(a.length)[None, :] >= n[:, None] - KEEP_RIGHT
    border = live & (left | right)
    use = live & ~border
    bias = (a.bias == b.bias) if compare_bias else (a.bias == 0)
    return (
        mx.array_equal(a.key, b.key),
        mx.all((~(live if compare_bias else border)) | bias),
        mx.all((~(live if compare_value else border))[:, :, None] | (a.value == b.value)),
        use,
    )


def metrics(source, basis, target, lengths, compare_bias=False, compare_value=False):
    same, same_bias, same_value, use = check_layer(
        basis, target, lengths, compare_bias, compare_value
    )
    v = source.interior()[1]
    lo = v.min(axis=1, keepdims=True)
    hi = v.max(axis=1, keepdims=True)
    values = target.value
    escaped = use[:, :, None] & ((values < lo) | (values > hi))
    return mx.stack(
        [
            f32(same),
            f32(same_bias),
            f32(same_value),
            f32(use.sum()),
            f32(escaped.sum()),
            f32(mx.any(escaped, axis=(1, 2)).sum()),
            f32(mx.abs(v).max()),
            f32(mx.where(use[:, :, None], mx.abs(values), 0.0).max()),
            mx.where(use, target.bias, mx.inf).min(),
            mx.where(use, target.bias, -mx.inf).max(),
        ]
    )


def audit(frames, article):
    names = [name for name, f in frames.items() if isinstance(f.banks[0], Ragged)]
    rows = defaultdict(list)
    for i, source in enumerate(frames["full"].banks):
        dense = {name: padded(frames[name].banks[i]) for name in names}
        records = []
        for name in names:
            ref = "future_raw" if name in ("once", "future_share", "future_raw") else "raw"
            lengths = frames[name].banks[i].sizes
            if lengths != frames[ref].banks[i].sizes:
                raise ArithmeticError("Mismatched head lengths")
            parent = COPIES.get(name, "published" if name in ("ridge", "clip") else ref)
            if parent != ref:
                records.append(mx.array_equal(dense[parent].key, dense[ref].key))
            z = metrics(
                source,
                dense[parent],
                dense[name],
                lengths,
                parent != ref,
                name in COPIES or name in ("equal", ref),
            )
            rows[name].append(z)
        mx.eval(records, [rows[k][-1] for k in names])
        if records and not bool(mx.stack(records).all()):
            raise ArithmeticError("Intervention changed the basis")
    out = []
    for name in names:
        z = np.asarray(mx.stack(rows[name])).astype(float)
        if not np.isfinite(z).all() or not (z[:, :3] == 1).all():
            raise ArithmeticError(f"Unmatched keys, boundaries, weights or copies for {name}")
        out.append(
            dict(
                article=article,
                name=name,
                positions=int(z[:, 3].sum()),
                outside=int(z[:, 4].sum()),
                heads_outside=int(z[:, 5].sum()),
                original=z[:, 6].max().item(),
                peak=z[:, 7].max().item(),
                low=z[:, 8].min().item(),
                high=z[:, 9].max().item(),
            )
        )
    return out


def require(rows, keys, article, positions):
    if sorted(x["name"] for x in rows) != sorted(keys):
        raise ValueError("Incomplete memory diagnostics")
    for x in rows:
        name = x["name"]
        if x["article"] != article or x["positions"] != positions:
            raise ValueError("Wrong positions or story")
        if (
            not 0 <= x["heads_outside"] <= 288
            or not 0 <= x["outside"] <= positions * 128
            or not x["low"] <= x["high"]
            or not np.isfinite([x[k] for k in ("original", "peak", "low", "high")]).all()
        ):
            raise ValueError("Invalid diagnostics")
        if name.startswith(BOUNDED) and (x["low"] < 0 or x["outside"]):
            raise ArithmeticError("Constrained fit left the allowed range")
        if name in ("raw", "future_raw", "equal", "clip") and x["outside"]:
            raise ArithmeticError("Control should have stayed in range")
