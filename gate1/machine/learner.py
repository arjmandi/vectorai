"""Differentiable writers for the family in EQUATIONS.md. Public training trajectories only."""

import argparse
import json
from time import perf_counter

import mlx.core as mx
import numpy as np
from common import CACHE, OUTPUT, TASKS, digest, save_json, verify
from hidden import READER, trajectory_path
from modulation_train import losses, signs, straight
from network import initial_adam, python_params
from optimize import adam

from .equation import SIZES, STEPS
from .packet import BLOCK, FAMILIES, HAAR, MODES, TILE, WIDTH, Design, masks

HOME = CACHE / "machine" / "public"
SEED = 315981
N = 48
BATCH = 8
STEPS_FIT = 4800
BOTTLENECK = 192
INVERSE = ("in", "out", "b0", "b1")


def path(design, part):
    return HOME / f"{design.code}-{part}.npz"


def manifest(design):
    return OUTPUT / f"machine-fit-{design.code}.json"


def model(design, part):
    info = json.loads(manifest(design).read_text())[part]
    with np.load(verify(path(design, part), info["sha256"])) as bag:
        return dict(bag)


def tensor(p):
    return {k: mx.array(t, mx.float32) for k, t in p.items()}


def initialize(seed):
    rng = np.random.default_rng(seed)

    def weight(a, b, amp):
        return rng.standard_normal((a, b)) * amp / np.sqrt(a)

    params = {
        "in": weight(WIDTH * BLOCK, BOTTLENECK, 1.0),
        "b0": np.zeros(BOTTLENECK),
        "out": weight(BOTTLENECK, MODES, 1.0),
        "b1": np.zeros(MODES),
        "drive": weight(MODES, WIDTH * BLOCK, 0.5),
        "b": np.zeros(WIDTH),
    }
    for k, amp in zip(("q", "k", "v", "o", "m", "g"), (1.0, 1.0, 0.4, 0.4, 0.3, 0.3), strict=True):
        params[k] = weight(WIDTH, WIDTH, amp)
    return tensor(params)


def split(params):
    data = python_params(params)
    writer = {k: data[k].astype("<f4") for k in INVERSE}
    reader = {k: data[k].astype("<f2") for k in SIZES}
    return writer, reader


def basis(x, design, inverse=False):
    if not design.hierarchy:
        return x
    t = mx.array(HAAR.T if inverse else HAAR, mx.float32)
    return (t @ x.reshape(-1, 4, x.shape[-1])).reshape(x.shape)


def propose(params, y, design):
    batch = y.shape[0]
    grouped = basis(y.reshape(batch, -1, WIDTH * BLOCK), design)
    z = mx.tanh((grouped * 2) @ params["in"] + params["b0"])
    return z @ params["out"] + params["b1"]


def attention(z, w, design):
    batch, n, d = z.shape
    heads = design.heads
    length = n if design.global_graph else TILE

    def transform(key):
        return (z @ w[key]).reshape(-1, length, heads, d // heads).transpose(0, 2, 1, 3)

    q, k, v = map(transform, ("q", "k", "v"))
    logits = q @ k.transpose(0, 1, 3, 2) * (d // heads) ** -0.5
    output = mx.softmax(logits, axis=-1) @ v
    return output.transpose(0, 2, 1, 3).reshape(batch, n, d) @ w["o"]


def generate(code, w, design):
    p = (basis(code, design, inverse=True) @ w["drive"]).reshape(code.shape[0], -1, WIDTH)

    def residual(z):
        return w["b"] + z @ w["m"] + attention(z, w, design) + p * (1 + mx.tanh(z @ w["g"]))

    if design.family == "direct":
        first = residual(mx.tanh(p))
        second = first + 0.5 * (first - p) if design.memory else first
        return first, residual(mx.tanh(second))

    def rhs(state):
        if design.memory:
            h, memory = state[..., :WIDTH], state[..., WIDTH:]
            u = h + 0.5 * (h - memory)
        else:
            h, u = state, state
        out = -0.7 * h + 0.13 * (mx.roll(h, 1, -1) - mx.roll(h, -1, -1)) + residual(mx.tanh(u))
        return mx.concatenate([out, 2 * (h - memory)], axis=-1) if design.memory else out

    h = mx.zeros((*p.shape[:2], WIDTH * (1 + int(design.memory))))
    ds = 1 / STEPS
    for i in range(STEPS):
        a = rhs(h)
        b = rhs(h + ds / 2 * a)
        c = rhs(h + ds / 2 * b)
        d = rhs(h + ds * c)
        h = h + ds / 6 * (a + 2 * b + 2 * c + d)
        if i + 1 == STEPS // 2:
            early = h[..., :WIDTH]
    return early, h[..., :WIDTH]


def clip(state):
    params, mean, var = state
    out = dict(params)
    for k, limit in zip(
        ("q", "k", "v", "o", "m", "g"), (3.0, 3.0, 1.5, 1.5, 2.0, 2.0), strict=True
    ):
        u, d, v = np.linalg.svd(np.array(params[k], dtype=float), full_matrices=False)
        out[k] = mx.array((u * np.minimum(d, limit)) @ v, mx.float32)
    return out, mean, var


def input_pool():
    # The public projection used training sentences. Selection uses held suffixes
    # only as training diagnostics. No routing or test documents participate.
    learn, dev = [], []
    hashes = json.loads((OUTPUT / "states-train.json").read_text())
    for t in TASKS:
        z = np.load(verify(trajectory_path(t, "train"), hashes[str(t)]["sha256"]))
        n = len(z) // N
        cut = (n - max(1, n // 8)) * N
        learn.append(z[:cut])
        dev.append(z[cut : n * N].reshape(-1, N, WIDTH))
    return learn, np.concatenate(dev)


def mask_bank(design):
    # 2 to 6 bits per statement, simulating the actual prefix order.
    return mx.array(
        np.stack([masks(N, 32 + b, design.hierarchy) for b in range(2 * N // 8, 6 * N // 8 + 1)]),
        mx.float32,
    )


def quality(early, full, y, head):
    # All labels are obtained by applying the frozen projection reader to states.
    def cost(z):
        mse = losses(z, y, head, "state")
        both = losses(z, y, head, "roles")
        return mx.mean(0.6 * mse + 0.4 * both)

    return 0.2 * cost(early) + 0.8 * cost(full)


def train(design, steps, save):
    x, validation = input_pool()
    pool = mx.array(np.concatenate(x), mx.float32)
    dev = mx.array(validation, mx.float32)
    head = mx.array(np.load(READER), mx.float32)
    rng = np.random.default_rng(SEED + 76)
    candidates = mask_bank(design)
    size = len(validation)
    val_mask = candidates[mx.arange(size) % len(candidates), 1]
    end = np.cumsum([len(z) for z in x])
    start = np.r_[0, end[:-1]]
    state = initial_adam(initialize(SEED))

    def target(params, y, mask):
        logits = propose(params, y, design)
        first, final = generate(straight(logits) * mask, params, design)
        return quality(first, final, y, head) + 1e-4 * mx.mean(logits**2)

    update = adam(target)
    mx.eval(state, dev, pool, head, val_mask, candidates)
    begin = perf_counter()
    winner = np.inf, None
    trace = []
    for i in range(steps + 1):
        if i and i % 25 == 0:
            state = clip(state)
        if i % max(1, steps // 8) == 0 or i == steps:
            writer, reader = split(state[0])
            c = signs(propose(tensor(writer), dev, design)) * val_mask
            first, final = generate(c, tensor(reader), design)
            val = float(quality(first, final, dev, head))
            error = float(mx.sqrt(mx.sum((final - dev) ** 2) / mx.sum(dev**2)))
            if not np.isfinite(val):
                raise ArithmeticError("Non-finite selection loss")
            if val < winner[0]:
                winner = val, (writer, reader, i)
            trace.append(
                {"step": i, "validation": val, "rrse": error, "seconds": perf_counter() - begin}
            )
            print(
                design.code,
                i,
                round(val, 5),
                round(error, 5),
                round(perf_counter() - begin, 1),
                flush=True,
            )
        if i == steps:
            break
        which = rng.integers(len(x), size=BATCH)
        rows = rng.integers(start[which], end[which] - N + 1)
        ids = mx.array(rows[:, None] + np.arange(N), mx.int32)
        rates = mx.array(rng.integers(len(candidates), size=BATCH), mx.int32)
        # One fifth of rows are deliberately truncated at the first packet.
        final_mask = mx.array(rng.random(BATCH) >= 0.2, mx.int32)
        mask = candidates[rates, final_mask]
        lr = 0.0025 * (0.55 + 0.45 * np.cos(np.pi * (i + 1) / steps))
        lr *= np.sqrt(1 - 0.999 ** (i + 1)) / (1 - 0.9 ** (i + 1))
        state, value = update(state, pool[ids], mask, mx.array(lr, mx.float32))
        mx.eval(state, value)
    if save:
        writer, reader, step = winner[1]
        entry = {
            "family": design.family,
            "flags": design.flags,
            "steps": steps,
            "seed": SEED,
            "selected": step,
            "trace": trace,
            "train_rows": [len(t) for t in x],
            "validation": size * N,
        }
        HOME.mkdir(exist_ok=True, parents=True)
        for key, bank in (("writer", writer), ("reader", reader)):
            dest = path(design, key)
            np.savez(dest, **bank)
            entry[key] = {
                "bytes": dest.stat().st_size,
                "sha256": digest(dest),
                "scalars": sum(t.size for t in bank.values()),
            }
        save_json(manifest(design), entry)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    q.add_argument("--flags", type=int, nargs="+", choices=range(16), default=range(16))
    q.add_argument("--smoke", type=int)
    args = q.parse_args()
    for flag in args.flags:
        for fam in args.families:
            d = Design(fam, flag)
            if args.smoke or not manifest(d).exists():
                train(d, args.smoke or STEPS_FIT, not args.smoke)
                mx.clear_cache()
            else:
                for part in ("reader", "writer"):
                    model(d, part)
