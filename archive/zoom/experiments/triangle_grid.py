"""Verify the tile count with basis-valued suffixes, including bfloat16 and real call shapes."""

import argparse
from collections import defaultdict

import mlx.core as mx
import numpy as np

from src.folio_mask import causal
from src.triangle import explicit_loop, exposed, key_width

from .triangle_cases import all_cases, write


def measure(n, t, d, heads, dtype, device):
    if t < 1 or d not in (64, 128) or heads % 4:
        raise ValueError("Invalid attention shape")
    q = mx.zeros((1, heads, t, d), dtype=dtype)
    k = mx.zeros((1, heads // 4, n + t, d), dtype=dtype)
    result = []
    for name, mask in (("shortcut", "causal"), ("explicit", causal(n, t))):
        counts = set()
        probs = []
        for start in range(0, t, d):
            positions = min(d, t - start)
            v = mx.concatenate(
                [
                    mx.zeros((n + start, d), dtype=dtype),
                    mx.eye(d, dtype=dtype)[:positions],
                    mx.zeros((t - start - positions, d), dtype=dtype),
                ]
            )
            value = mx.broadcast_to(v[None, None], k.shape)
            y = mx.fast.scaled_dot_product_attention(q, k, value, mask=mask, scale=d**-0.5)
            first = np.asarray(y[0, 0, :, :positions].astype(mx.float32))
            if not np.isfinite(first).all() or np.any(first < 0):
                raise ArithmeticError("Invalid weights")
            future = np.arange(start, start + positions)[None, :] > np.arange(t)[:, None]
            extra = np.where(future, first, 0)
            counts.update(np.flatnonzero(extra.sum(axis=1)).tolist())
            probs.append(extra.sum(1, dtype=float))
            if name == "explicit":
                manual = (~future) / (1 + n + np.arange(t)[:, None])
                if np.max(abs(first - manual) * (1 + n + np.arange(t)[:, None])) > 0.01:
                    raise ArithmeticError("Explicit weight out of bounds")
        active = exposed(n, t, d) if name == "shortcut" and device == "gpu" else 0
        expected = {i for i, _ in explicit_loop(n, t, d)} if active else set()
        if len(counts) != active or counts != expected:
            raise ArithmeticError((device, name, n, t, d, heads, len(counts), active))
        result.extend((len(counts), float(np.sum(probs, axis=0).max())))
    return result


def grid(d):
    b = key_width(d)
    for n in range(96, 96 + b):
        lengths = {1, 2, 7, 8, 9, 16, 31, 32, 33, 63, 64, 65, 79, 80, 95, 96, 97, 127, 128}
        for j in (32, 64, 96):
            aligned = j + (-n % b)
            lengths.update((aligned - 1, aligned, aligned + 1))
        for t in sorted(lengths):
            yield n, t


def sample():
    # Up to two distinct last chunks in each nonempty family and risk stratum.
    used = defaultdict(set)
    for c in all_cases():
        for e in c.events:
            pair = (e.length - e.last, e.last)
            key = c.study, bool(e.local)
            if len(used[key]) < 2:
                used[key].add(pair)
    return sorted(set().union(*used.values()))


def summary(v):
    count, leak, repaired, fix = zip(*v, strict=True)
    return dict(
        cases=len(v),
        nonzero=sum(i > 0 for i in count),
        rows=sum(count),
        maximum=max(leak),
        fixed_rows=sum(repaired),
        fixed_max=max(fix),
    )


def run(device):
    mx.set_default_device(getattr(mx, device))
    rows = []
    for d in (64, 128):
        for kind in ("float32", "float16", "bfloat16"):
            values = [measure(n, t, d, 4, getattr(mx, kind), device) for n, t in grid(d)]
            rec = dict(
                device=device, source="grid", width=d, precision=kind, heads=4, **summary(values)
            )
            print(rec, flush=True)
            rows.append(rec)
    if device == "gpu":
        values = [measure(n, t, 128, 32, mx.bfloat16, device) for n, t in sample()]
        rec = dict(
            device=device,
            source="sample",
            width=128,
            precision="bfloat16",
            heads=32,
            **summary(values),
        )
        print(rec, flush=True)
        rows.append(rec)
    write("grid_" + device, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("device", choices=("cpu", "gpu"))
    run(p.parse_args().device)
