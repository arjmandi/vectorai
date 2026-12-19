"""Learn a shared vector field or a direct map. No target collections or QA labels."""

import argparse
from time import perf_counter

import mlx.core as mx
import numpy as np
from common import CACHE, OUTPUT, TASKS, digest, save_json
from hidden import READER, trajectory_path
from modulated import KINDS, LOSSES, MODES, WIDTH
from network import initial_adam, python_params
from optimize import adam
from record import STEPS

SEED = 191445
BATCH = 12
BLOCKS = 12
HIDDEN = 192
TRAINING_STEPS = 8400


def path(kind, loss, part):
    return CACHE / f"mod-{kind}-{loss}-{part}.npz"


def initialize(kind, seed):
    rng = np.random.default_rng(seed)

    def matrix(a, b, amplitude=1.0):
        return rng.standard_normal((a, b)) * (amplitude / np.sqrt(b))

    params = {
        "e0": matrix(HIDDEN, WIDTH),
        "e1": matrix(MODES, HIDDEN),
        "f0": np.zeros(HIDDEN),
        "f1": np.zeros(MODES),
    }
    if kind == "dynamic":
        params.update(
            m=matrix(WIDTH, WIDTH, 0.35),
            u=matrix(WIDTH, MODES, 1),
            v=matrix(MODES, WIDTH, 0.75),
            b=rng.standard_normal(WIDTH) * 0.35,
        )
    else:
        params.update(
            w1=matrix(110, MODES), w2=matrix(WIDTH, 110, 0.75), b1=np.zeros(110), b2=np.zeros(WIDTH)
        )
    return {k: mx.array(t, mx.float32) for k, t in params.items()}


def propose(w, y):
    # This inverse proposal is used only at the writer.
    hidden = mx.tanh((2 * y) @ w["e0"].T + w["f0"])
    return hidden @ w["e1"].T + w["f1"]


def signs(x):
    return mx.where(x >= 0, mx.ones_like(x), -mx.ones_like(x))


def straight(x):
    soft = mx.tanh(x)
    return soft + mx.stop_gradient(signs(x) - soft)


def delta(x, axis):
    return mx.roll(x, 1, axis) - mx.roll(x, -1, axis)


def endpoint(params, c, kind):
    rho = c + 0.125 * delta(c, 1)
    if kind == "static":
        return mx.tanh(rho @ params["w1"].T + params["b1"]) @ params["w2"].T + params["b2"]
    a, u, v = params["m"].T, params["u"].T, params["v"].T

    def rhs(h):
        left, right = mx.roll(h, 1, 1), mx.roll(h, -1, 1)
        z = mx.tanh(h + 0.125 * left - 0.0625 * right)
        drift = params["b"] - 0.7 * h + 0.17 * delta(h, 2) + 0.09 * (left - right)
        return drift + z @ a + ((z @ v) * rho) @ u

    h = mx.zeros((*c.shape[:2], WIDTH))
    ds = 1 / STEPS
    for _ in range(STEPS):
        k1 = rhs(h)
        k2 = rhs(h + (ds / 2) * k1)
        k3 = rhs(h + (ds / 2) * k2)
        k4 = rhs(h + ds * k3)
        h = h + (ds / 6) * (k1 + 2 * (k2 + k3) + k4)
    return h


def losses(pred, y, reader, loss):
    """One loss per *statement*. No questions, labels or support marks."""
    mse = mx.mean(mx.square(pred - y), axis=-1) * 4.0
    if loss == "state":
        return mse
    target = y @ reader[:-1] + reader[-1]
    scores = (pred @ reader[:-1] + reader[-1]) * 6.0
    verb = mx.argmax(target[..., :5], axis=-1)
    place = verb < 2
    give = verb == 4
    first = 0
    ce = mx.zeros_like(mse)
    for count, mask in zip((5, 7, 6, 3, 4), (1.0, 1.0, place, ~place, give), strict=True):
        expected = mx.argmax(target[..., first : first + count], axis=-1, keepdims=True)
        a = scores[..., first : first + count]
        value = mx.logsumexp(a, axis=-1) - mx.take_along_axis(a, expected, axis=-1)[..., 0]
        ce = ce + value * mask
        first += count
    weight = 1.0 + 1.5 * ((verb == 1) | give).astype(mx.float32)
    return mse + weight * ce / (3.0 + give.astype(mx.float32))


def clip_recurrent(state):
    params, mean, var = state
    out = dict(params)
    for key, limit in (("m", 4.5), ("u", 3.5), ("v", 2.5)):
        u, s, vt = np.linalg.svd(np.array(params[key], dtype=np.float64), full_matrices=False)
        out[key] = mx.array((u * np.minimum(s, limit)) @ vt, mx.float32)
    return out, mean, var


def input_pool():
    # Keep a suffix of each training text for selection. The frozen projection
    # already saw the training vocabulary. These suffixes are not test sets.
    learn, dev = [], []
    for task in TASKS:
        z = np.load(trajectory_path(task, "train"))
        size = (len(z) // (4 * BLOCKS)) * (4 * BLOCKS)
        trail = max(1, int(0.125 * size // (4 * BLOCKS))) * (4 * BLOCKS)
        learn.append(z[: size - trail])
        dev.append(z[size - trail : size].reshape(-1, BLOCKS, WIDTH))
    return learn, np.concatenate(dev)


def pack_mask(rng, shape):
    ability = rng.uniform(0, 1, size=(shape[0], 1))
    signature = np.ones((*shape, MODES), dtype=np.float32)
    signature[..., -1] = rng.random(shape) < ability
    return signature


def split_params(params):
    data = python_params(params)
    inv = {k: v.astype("<f4") for k, v in data.items() if k in ("e0", "e1", "f0", "f1")}
    field = {k: v.astype("<f2") for k, v in data.items() if k not in inv}
    return inv, field


def fit(kind, loss, steps, save):
    x, validate = input_pool()
    pool = mx.array(np.concatenate(x), mx.float32)
    val = mx.array(validate, mx.float32)
    decoder = mx.array(np.load(READER), mx.float32)
    rng = np.random.default_rng(SEED + 135)
    mask_val = mx.array(pack_mask(rng, validate.shape[:2]))
    last = np.cumsum([len(z) for z in x])
    start = np.r_[0, last[:-1]]
    state = initial_adam(initialize(kind, SEED))

    def target(params, y, mask):
        logits = propose(params, y)
        c = straight(logits) * mask
        out = endpoint(params, c, kind)
        e = losses(out.reshape(-1, 24), y.reshape(-1, 24), decoder, loss)
        return mx.mean(e) + 1e-4 * mx.mean(mx.square(logits))

    update = adam(target)
    times = []
    stamp = perf_counter()
    best = (np.inf, None)
    mx.eval(state, pool, decoder, mask_val, val)
    for i in range(steps + 1):
        if kind == "dynamic" and i and i % 20 == 0:
            state = clip_recurrent(state)
        if i % max(1, steps // 12) == 0 or i == steps:
            inv, d = split_params(state[0])
            inv_mx = {k: mx.array(v, mx.float32) for k, v in inv.items()}
            d_mx = {k: mx.array(v, mx.float32) for k, v in d.items()}
            c = signs(propose(inv_mx, val)) * mask_val
            pred = endpoint(d_mx, c, kind)
            loss_value = float(
                mx.mean(losses(pred.reshape(-1, 24), val.reshape(-1, 24), decoder, loss))
            )
            error = float(mx.sqrt(mx.sum((pred - val) ** 2) / mx.sum(val**2)))
            if not np.isfinite(loss_value):
                raise ArithmeticError("Non-finite training loss")
            if loss_value < best[0]:
                best = loss_value, (inv, d, i)
            times.append(
                {
                    "step": i,
                    "selection": loss_value,
                    "rrse": error,
                    "seconds": perf_counter() - stamp,
                }
            )
            print(
                kind,
                loss,
                i,
                round(loss_value, 5),
                round(error, 5),
                round(perf_counter() - stamp, 1),
                flush=True,
            )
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
            "loss": loss,
            "steps": steps,
            "seed": SEED,
            "selected": i,
            "curve": times,
        }
        for label, par in (("writer", inv), ("reader", d)):
            dest = path(kind, loss, label)
            np.savez(dest, **par)
            entry[label] = {
                "bytes": dest.stat().st_size,
                "sha256": digest(dest),
                "scalars": sum(t.size for t in par.values()),
            }
        save_json(OUTPUT / f"mod-{kind}-{loss}.json", entry)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    p.add_argument("--losses", nargs="+", choices=LOSSES, default=LOSSES)
    p.add_argument("--smoke", type=int)
    args = p.parse_args()
    for k in args.kinds:
        for objective in args.losses:
            fit(k, objective, args.smoke or TRAINING_STEPS, not args.smoke)
            mx.clear_cache()
