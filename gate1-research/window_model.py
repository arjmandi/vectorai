"""State reconstruction from one ordered mixed-task wire and public assets."""

import numpy as np
from window_wire import PROFILES, initial

SPAN = 12
D = 64
HEADS = 2
KEY = 12
VALUE = 24
STEPS = 4
SCALE = 0.8


def features(x, off, conf, profile, frame):
    n = len(x)
    a = (x - frame["center"]) @ frame["basis"]
    group = np.searchsorted(off[1:], np.arange(n), side="right")
    identity = np.eye(3, dtype="f4")
    pos = np.eye(SPAN, dtype="f4")[np.arange(n) % SPAN]
    return np.column_stack(
        (
            a / SCALE,
            pos * 2.0,
            identity[group],
            conf,
            np.broadcast_to(identity[PROFILES.index(profile)], (n, 3)),
        )
    ).astype("f4")


def windows(seq):
    n = len(seq)
    count = (n + SPAN - 1) // SPAN
    a = np.zeros((count * SPAN, seq.shape[1]), dtype=seq.dtype)
    a[:n] = seq
    return a.reshape(count, SPAN, -1), (np.arange(len(a)) < n).reshape(count, SPAN)


def attend(u, prefix, p, mask):
    qkv = u @ p[prefix + "att"]
    q, k, v = np.split(qkv, [HEADS * KEY, 2 * HEADS * KEY], axis=-1)

    def split(t):
        return t.reshape(len(t), SPAN, HEADS, -1).swapaxes(1, 2)

    q, k, v = map(split, (q, k, v))
    scores = (q @ k.swapaxes(-1, -2)) * (1 / np.sqrt(KEY))
    scores += p[prefix + "bias"]
    scores = np.where(mask[:, None, None, :], scores, -np.inf)
    a = np.exp(scores - scores.max(axis=-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    return a, v


def flow(u, h, mask, p, i=0, frozen=None, disable=False):
    a = f"l{i}_"
    if a + "att" not in p:
        x = np.concatenate((u, h), -1)
    else:
        alpha, v = attend(u, a, p, mask)
        if frozen is not None:
            alpha = frozen
        context = (alpha @ v).swapaxes(1, 2).reshape(len(u), SPAN, HEADS * VALUE)
        if disable:
            context *= 0
        x = np.concatenate((u, h, context), -1)
    return np.tanh(x @ p[a + "a"] + p[a + "b"]) @ p[a + "c"] + p[a + "d"] - 0.5 * (u - h)


def run(features, p, mode, steps=STEPS, disable=False, freeze=False):
    a, valid = windows(features)
    h = np.tanh(a @ p["init"] + p["initb"])
    frozen = attend(h, "l0_", p, valid)[0] if mode == "frozen" or freeze else None

    def f(u, i=0):
        return flow(u, h, valid, p, i, frozen, disable)

    u = h.copy()
    if mode == "ode":
        for _ in range(steps):
            a = f(u)
            b = f(u + a / (2 * steps))
            c = f(u + b / (2 * steps))
            d = f(u + c / steps)
            u += (a + 2 * b + 2 * c + d) / (6 * steps)
    else:
        layers = {"one": 1, "point": 1, "tied": 4, "frozen": 4, "stack": 4, "deep": 16}[mode]
        for j in range(layers):
            u += f(u, j if mode == "stack" else 0) / layers
    return ((u @ p["out"] + p["outb"]).reshape(len(valid) * SPAN, -1))[: len(features)]


def reconstruct(x, off, conf, mode, profile, p, net=None, **opts):
    if mode == "mean" or not conf.any():
        return x
    a = features(x, off, conf, profile, p)
    correction = run(a, net, mode, **opts)
    return x + correction @ p["basis"].T


def solve(wire, p, net=None, **opts):
    return reconstruct(*initial(wire, p), p, net, **opts)
