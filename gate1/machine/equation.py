"""Standalone CPU reader for continuous and static conditional state representations."""

import numpy as np

from .packet import BLOCK, HAAR, MODES, TILE, WIDTH, read

STEPS = 8
SIZES = {
    "drive": (MODES, BLOCK * WIDTH),
    "b": (WIDTH,),
    **{k: (WIDTH, WIDTH) for k in ("m", "g", "q", "k", "v", "o")},
}


def attention(z, w, design):
    n, d = z.shape
    heads = design.heads
    length = n if design.global_graph else TILE

    def project(k):
        return (z @ w[k]).reshape(-1, length, heads, d // heads).transpose(0, 2, 1, 3)

    q, k, v = map(project, ("q", "k", "v"))
    logits = q @ k.swapaxes(-1, -2) * (d // heads) ** -0.5
    logits -= logits.max(axis=-1, keepdims=True)
    np.exp(logits, out=logits)
    logits /= logits.sum(axis=-1, keepdims=True)
    return (logits @ v).transpose(0, 2, 1, 3).reshape(n, d) @ w["o"]


def drive(signs, w, design):
    c = signs
    if design.hierarchy:
        c = (HAAR.T @ c.reshape(-1, 4, MODES)).reshape(-1, MODES)
    return (c @ w["drive"]).reshape(-1, WIDTH)


def rhs(state, p, w, design, disable_attention=False):
    h = state[..., :WIDTH]
    u = h
    if design.memory:
        memory = state[..., WIDTH:]
        u = h + 0.5 * (h - memory)
    z = np.tanh(u)
    out = -0.7 * h + 0.13 * (np.roll(h, 1, -1) - np.roll(h, -1, -1)) + w["b"]
    out += z @ w["m"] + p * (1 + np.tanh(z @ w["g"]))
    if not disable_attention:
        out += attention(z, w, design)
    return np.concatenate([out, 2 * (h - memory)], axis=-1) if design.memory else out


def direct(p, w, design, disable_attention=False):
    def residual(z):
        f = np.tanh(z)
        att = 0.0 if disable_attention else attention(f, w, design)
        return w["b"] + f @ w["m"] + att + p * (1 + np.tanh(f @ w["g"]))

    first = residual(p)
    second = first + 0.5 * (first - p) if design.memory else first
    return first, residual(second)


def evaluate(signs, w, design, *, early_only=False, reference=False, disable_attention=False):
    if set(w) != set(SIZES) or any(np.shape(w[k]) != s for k, s in SIZES.items()):
        raise ValueError("Invalid shared reader")
    w = {k: np.asarray(t, dtype=float) for k, t in w.items()}
    p = drive(signs, w, design)
    if design.family == "direct":
        if reference:
            raise ValueError("No differential equation")
        if early_only:
            z = np.tanh(p)
            a = 0.0 if disable_attention else attention(z, w, design)
            return w["b"] + z @ w["m"] + a + p * (1 + np.tanh(z @ w["g"])), None
        return direct(p, w, design, disable_attention)
    shape = (len(p), WIDTH * (1 + int(design.memory)))
    h = np.zeros(shape)

    def f(state):
        return rhs(state, p, w, design, disable_attention)

    if reference:
        from scipy.integrate import solve_ivp

        sol = solve_ivp(
            lambda t, y: f(y.reshape(shape)).ravel(),
            (0, 1),
            h.ravel(),
            t_eval=[0.5, 1.0],
            method="DOP853",
            rtol=2e-9,
            atol=1e-10,
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        return tuple(v.reshape(shape)[:, :WIDTH].copy() for v in sol.y.T)
    ds = 1 / STEPS
    for i in range(STEPS):
        a = f(h)
        b = f(h + 0.5 * ds * a)
        c = f(h + 0.5 * ds * b)
        d = f(h + ds * c)
        h += ds / 6 * (a + 2 * b + 2 * c + d)
        if i + 1 == STEPS // 2:
            early = h[:, :WIDTH].copy()
            if early_only:
                return early, None
    return early, h[:, :WIDTH].copy()


def restore(wire, w, **options):
    design, _, n, signs = read(wire)
    first, final = evaluate(signs, w, design, **options)
    return first[:n], None if final is None else final[:n]
