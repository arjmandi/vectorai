"""Diagnostics for the fitted all-site equation. No fitting and no reader selection."""

import numpy as np
from accuracy import compare
from particles import probabilities, read, solve
from record import STEPS, grid
from scipy.integrate import solve_ivp


def diagnostics(wire, end):
    s, par = read(wire)
    if s.kind != "evolving":
        raise ValueError("Only for full dynamics")
    x = grid(s.n, s.p)[0]
    idx = np.arange(min(s.n, 128)) * s.n // min(s.n, 128)
    # RK4 applied to the positional columns. r is the computed final multiplier.
    t = -1 / STEPS
    r = (1 + t + t**2 / 2 + t**3 / 6 + t**4 / 24) ** STEPS

    def prob(content, scale):
        u = np.concatenate([content, scale * x], axis=1)
        return probabilities(u[idx] @ par["q"].T, u @ par["k"].T)

    start = prob(np.zeros_like(end), 1.0)
    scheduled = prob(np.zeros_like(end), r)
    final = prob(end, r)
    out = {
        "sites": s.n,
        "query_rows": len(idx),
        "value_cross_norm": float(np.linalg.norm(par["v"][:, s.a :])),
        "tv_time": float(0.5 * np.abs(final - start).sum() / len(idx)),
        "tv_content": float(0.5 * np.abs(final - scheduled).sum() / len(idx)),
    }
    for key, p in (("initial", start), ("endpoint", final)):
        out[key + "_self"] = float(p[np.arange(len(idx)), idx].mean())
        out[key + "_bits"] = float(-(p * np.log2(np.maximum(p, 1e-300))).sum() / len(idx))
    return out


def continuous(wire, block=192):
    """High accuracy check, integrating all content coordinates and every interaction."""
    s, w = read(wire)
    if s.kind != "evolving":
        raise ValueError("Expected complete attention system")
    z = grid(s.n, s.p)[0]
    pos = [z @ w[k][:, s.a :].T for k in ("q", "k", "v")]
    content = [w[k][:, : s.a].T for k in ("q", "k", "v")]

    def rhs(t, flat):
        c = flat.reshape(s.n, s.a)
        r = np.exp(-t)
        q, k, v = [c @ op + r * x for op, x in zip(content, pos, strict=True)]
        q *= s.d**-0.5
        out = np.empty_like(c)
        for start in range(0, s.n, block):
            sl = slice(start, start + block)
            dot = q[sl] @ k.T
            dot -= dot.max(axis=1, keepdims=True)
            np.exp(dot, out=dot)
            out[sl] = (dot @ v) / dot.sum(axis=1, keepdims=True) - c[sl]
            del dot
        return out.ravel()

    ode = solve_ivp(
        rhs, (0, 1), np.zeros(s.a * s.n), t_eval=[1.0], method="DOP853", rtol=2e-9, atol=1e-10
    )
    if not ode.success:
        raise ArithmeticError(ode.message)
    return ode.y[:, 0].reshape(s.n, s.a).copy()


def audit(wire, end):
    plain = solve(wire)[0]
    values = {"binary64_" + k: v for k, v in compare(end, plain).items()}
    reference = continuous(wire)
    values.update({"reference_" + k: v for k, v in compare(end, reference).items()})
    return reference, {**diagnostics(wire, end), **values}
