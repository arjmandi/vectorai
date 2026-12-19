"""Training-only shared dynamics and static map on two natural books, with no labels."""

import argparse
from time import perf_counter

import mlx.core as mx
import numpy as np
from common import OUTPUT, digest, save_json
from lexical_data import ASSETS, TRAIN, states
from modulated import KINDS, MODES, WIDTH
from modulation_train import (
    BATCH,
    BLOCKS,
    SEED,
    TRAINING_STEPS,
    clip_recurrent,
    endpoint,
    initialize,
    propose,
    signs,
    split_params,
    straight,
)
from network import initial_adam
from optimize import adam


def path(kind, part):
    return ASSETS / f"prior-{kind}-{part}.npz"


def input_pool():
    learn, dev = [], []
    for book in TRAIN:
        z = states(book)
        blocks = len(z) // (4 * BLOCKS)
        trail = max(1, blocks // 8)
        offset = (blocks - trail) * 4 * BLOCKS
        learn.append(z[:offset])
        dev.append(z[offset : blocks * 4 * BLOCKS].reshape(-1, BLOCKS, WIDTH))
    return learn, np.concatenate(dev)


def pack_mask(rng, shape):
    # Simulate the recorded floor increments of layout(), including phase.
    frequency = rng.random((shape[0], 1))
    phase = rng.random((shape[0], 1))
    counts = 10 + np.diff(np.floor(frequency * np.arange(shape[1] + 1) + phase), axis=1)
    return (np.arange(MODES) < counts[..., None]).astype(np.float32)


def fit(kind, steps, save):
    x, validate = input_pool()
    pool = mx.array(np.concatenate(x), mx.float32)
    val = mx.array(validate, mx.float32)
    rng = np.random.default_rng(SEED + 135)
    mask_val = mx.array(pack_mask(rng, validate.shape[:2]))
    last = np.cumsum([len(z) for z in x])
    start = np.r_[0, last[:-1]]
    state = initial_adam(initialize(kind, SEED))

    def target(params, y, mask):
        logits = propose(params, y)
        out = endpoint(params, straight(logits) * mask, kind)
        return 4.0 * mx.mean(mx.square(out - y)) + 1e-4 * mx.mean(mx.square(logits))

    update = adam(target)
    times = []
    stamp = perf_counter()
    best = (np.inf, None)
    mx.eval(state, pool, mask_val, val)
    for i in range(steps + 1):
        if kind == "dynamic" and i and i % 20 == 0:
            state = clip_recurrent(state)
        if i % max(1, steps // 12) == 0 or i == steps:
            inv, d = split_params(state[0])
            inv_mx = {k: mx.array(v, mx.float32) for k, v in inv.items()}
            d_mx = {k: mx.array(v, mx.float32) for k, v in d.items()}
            c = signs(propose(inv_mx, val)) * mask_val
            pred = endpoint(d_mx, c, kind)
            error = float(mx.sqrt(mx.sum((pred - val) ** 2) / mx.sum(val**2)))
            if not np.isfinite(error):
                raise ArithmeticError("Non-finite training loss")
            if error < best[0]:
                best = error, (inv, d, i)
            times.append({"step": i, "rrse": error, "seconds": perf_counter() - stamp})
            print(kind, i, round(error, 6), round(perf_counter() - stamp, 1), flush=True)
        if i == steps:
            break
        which = rng.integers(len(x), size=BATCH)
        indices = rng.integers(start[which], last[which] - 4 * BLOCKS + 1)
        rows = mx.array(indices[:, None] + np.arange(4 * BLOCKS), mx.int32)
        y = pool[rows].reshape(BATCH, BLOCKS, WIDTH)
        mask = mx.array(pack_mask(rng, (BATCH, BLOCKS)))
        lr = 0.0025 * (0.55 + 0.45 * np.cos(np.pi * (i + 1) / steps))
        lr *= np.sqrt(1 - 0.999 ** (i + 1)) / (1 - 0.9 ** (i + 1))
        state, value = update(state, y, mask, mx.array(lr, mx.float32))
        mx.eval(state, value)
    if save:
        inv, d, i = best[1]
        entry = {
            "kind": kind,
            "steps": steps,
            "seed": SEED,
            "selected": i,
            "fit": [len(z) for z in x],
            "validation": validate.size // 24,
            "curve": times,
        }
        for label, par in (("writer", inv), ("reader", d)):
            dest = path(kind, label)
            np.savez(dest, **par)
            entry[label] = {
                "bytes": dest.stat().st_size,
                "sha256": digest(dest),
                "scalars": sum(t.size for t in par.values()),
            }
        save_json(OUTPUT / f"lexical-{kind}.json", entry)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    p.add_argument("--smoke", type=int)
    args = p.parse_args()
    for k in args.kinds:
        fit(k, args.smoke or TRAINING_STEPS, not args.smoke)
        mx.clear_cache()
