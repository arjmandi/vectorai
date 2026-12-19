"""Independently choose a contextual record from embeddings, task lengths and public data."""

import hashlib
from time import perf_counter as clock

import numpy as np
import window_static
from window_head import infer
from window_model import reconstruct
from window_wire import (
    ACTORS,
    METHODS,
    PROFILES,
    RECIP,
    TASKS,
    fit,
    initial,
    positions,
    reduce_events,
    relabel,
)

from machine import attributes

CAP = 2048


def target(y, h, p, off):
    raw, w = infer(y, h)
    f = raw.copy()
    f[:, 4] = ACTORS[f[:, 4]]
    changed = 0
    for j, t in enumerate(TASKS):
        valid = {tuple(row) for row in p[f"facts{t}"] if not (row[0] < 2 and row[2] < 0)}
        bad = [i for i in range(off[j], off[j + 1]) if tuple(f[i]) not in valid]
        if bad:
            # Restrict to valid training combinations only when independent argmax heads disagree.
            grid = np.array(sorted(valid))
            grid[:, 4] = RECIP[grid[:, 4]]
            logits = y[bad] @ h["weights"] + h["intercept"]
            parts = np.split(logits[:, : sum(attributes.WIDTHS)], attributes.SPLITS, axis=1)
            merit = sum(
                (r[:, col.clip(min=0)] - r.max(1, keepdims=True)) * (col >= 0)
                for col, r in zip(grid.T, parts, strict=True)
            )
            grid[:, 4] = ACTORS[grid[:, 4]]
            f[bad] = grid[merit.argmax(1)]
            changed += len(bad)
    pre = reduce_events(f, off, p)
    mask = f[:, 0] >= 2
    mask[off[2] :] = True
    mask[positions(pre[2], off)[0]] = True
    return raw, w, f, mask, pre, changed


def loss(y, z, base, word, mask, h):
    f, w = infer(z, h)
    semantic = float((base[mask] != f[mask]).any(1).mean())
    wording = float((w != word).any(1).mean())
    geometry = float(np.sum((y - z) ** 2, dtype=float) / np.sum(y * y, dtype=float))
    return dict(
        loss=geometry + 2 * semantic + 0.002 * wording,
        sem=semantic,
        wording=wording,
        geometry=geometry,
    )


def propose(y, off, h, p, nets, bank):
    # Reuse identical subcomputations only. Charge full common costs to each method.
    start = clock()
    base, w, f, required, pre, bad = target(y, h, p, off)
    setup = clock() - start
    shared = {}
    for profile in PROFILES:
        start = clock()
        blob, meta = fit(y, f, off, p, CAP, profile, pre)
        x, o, c, _, label = initial(blob, p)
        np.testing.assert_array_equal(o, off)
        assert label == profile
        shared[profile] = (blob, meta, x, c, clock() - start)
    for m in METHODS:
        records = {}
        for profile in PROFILES:
            blob, meta, x, c, elapsed = shared[profile]
            t = clock()
            wire = relabel(blob, m)
            assert wire[32:] == blob[32:]
            z = reconstruct(x, off, c, m, profile, p, nets[m])
            score = loss(y, z, base, w, required, h)
            cost = clock() - t + elapsed
            info = dict(
                **meta,
                **score,
                setup_s=setup,
                profile=profile,
                evaluate_s=cost,
                adjusted=bad,
                payload=hashlib.sha256(wire[32:]).hexdigest(),
            )
            records[profile] = (wire, info)
        chosen = min(records, key=lambda k: records[k][1]["loss"])
        fit_s = setup + sum(v[1]["evaluate_s"] for v in records.values())
        for profile, (wire, info) in records.items():
            yield (
                m + "_" + profile,
                wire,
                dict(**info, method=m, fit_s=fit_s, selected=profile == chosen),
            )
    for m in window_static.MODES:
        t = clock()
        wire, meta = window_static.encode(y, h, bank, m, CAP)
        yield m, wire, dict(**meta, method=m, selected=True, fit_s=clock() - t)
