"""Independent reference calculations on normalized query and key measurements."""

import csv
from hashlib import sha256

import numpy as np

from .guten import check
from .heather_bank import ROOT, Bundle, file
from .heather_flow import BANDS, LAYERS, check_law, statistics
from .tulip import digest


def read(stage):
    with (ROOT / "results" / f"heather_{stage}_pack.csv").open() as f:
        return list(csv.DictReader(f))


def inputs(stage, row):
    f = file(row["book"], row["depth"])
    check(row["part"] == stage and digest(f) == row["sha"])
    with np.load(f) as z:
        task = Bundle(**z).verify(row["seed"])
    check(len(task.inputs) == int(row["prefix"]) and len(task.keys) == int(row["unique"]))
    return task


def sha(a):
    t = np.ascontiguousarray(a)
    return sha256(memoryview(t).cast("B")).hexdigest()


def reference(q, k, factor, prefix_length, request, lft, right):
    """CPU softmax over physical visible slices, no padded or blocked entries."""
    h, m, d = q.shape
    check(k.shape == (h, prefix_length + m, d))
    result = np.zeros((2, h, right - lft + 1), "d")
    for t in range(m):
        if request <= t < m - 1:
            continue
        a = q[:, t].astype(float)
        stop = prefix_length + t + 1
        z = np.einsum("ij,ikj->ik", a, k[:, :stop].astype(float)) * factor
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        s = 0 if t < request else 1
        ratio = 1 / request if s == 0 else 1
        result[s, :, :-1] += ratio * p[:, lft:right]
        result[s, :, -1] += ratio * (p[:, :lft].sum(1) + p[:, right:].sum(1))
    check(np.max(abs(result.sum(-1) - 1)) < 1e-12)
    return result


def compare(x, actual, neutral, channels, chosen):
    """Double-precision reconstruction of the complete dyadic feature at each band."""
    check(actual.shape == neutral.shape and actual.shape[0] == LAYERS)
    f = np.zeros_like(channels, dtype="d")
    laws = []
    n = LAYERS // BANDS
    for layer in range(LAYERS):
        a, b = actual[layer], neutral[layer]
        p = statistics(a, b)
        f[:, layer // n] += p.mean(1).transpose(1, 0, 2) / n
        if layer in chosen:
            for j in chosen[layer]:
                for probe in (0, 1):
                    laws.append(
                        dict(
                            layer=layer, head=j, probe=probe, **check_law(a[probe, j], b[probe, j])
                        )
                    )
    gap = np.abs(channels.astype("d") - f)
    check(float(gap.max()) < 3e-5 and (f[..., 6] >= f[..., 4]).all())
    return laws, dict(
        full_max=float(gap.max()),
        full_mean=float(gap.mean()),
        extreme=float(np.max(abs(actual.sum(-1, dtype=float) - 1))),
        laws=len(laws),
        terms=f.size,
        nodes=17,
        tokens=len(x.token),
    )


def cast(z):
    """Engineering comparison only. No format chosen by this function."""
    check((z >= 0).all() and (z <= 64).all())
    base = np.log1p(64 * 2**24)
    levels = np.rint(np.log1p(z * 2**24) * 255 / base).astype("u1")
    return dict(
        raw=z.astype("f"),
        half=z.astype("f2").astype("d"),
        byte=np.expm1(levels.astype("d") * base / 255) / 2**24,
    )


def discrepancy(a, b):
    diff = np.abs(a.astype("d") - b.astype("d"))
    v = np.linalg.norm(a.astype("d").ravel())
    return dict(
        largest=float(diff.max()),
        mean=float(diff.mean()),
        relative=float(np.linalg.norm(diff.ravel()) / max(1e-12, v)),
    )
