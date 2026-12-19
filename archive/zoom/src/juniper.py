"""Entropy steps for an additive path design, using only adjacent tables."""

from dataclasses import dataclass

import numpy as np

from .hickory import Design, Law, Result

CONTROLS = ("unit", "add", "exp")
TOL = 1e-10


def demand(valid):
    if not valid:
        raise ArithmeticError("Invalid trial or loss of support")


def conditional(row, tail, size, gain):
    """Shift by the row maximum. An inactive source has a row of zeros."""
    live = row > 0
    use = live.any(1)
    value = np.full(row.shape, -np.inf)
    np.log(row, out=value, where=live)
    value += size * gain + tail[None, :]
    maximum = np.where(use, value.max(1), 0.0)
    with np.errstate(under="ignore"):
        raw = np.exp(value - maximum[:, None])
    total = np.where(use, raw.sum(1), 1.0)
    step = raw / total[:, None]
    demand(np.isfinite(step).all() and np.array_equal(step > 0, live))
    return step, maximum + np.log(total)


def tilt(state, edges, h):
    if not np.isfinite(h) or h < 0 or len(edges) != len(state.pair):
        raise ValueError("Check gradient and step")
    future = np.zeros_like(state.marginal[-1])
    out = []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for t, g in zip(reversed(state.forward), reversed(edges), strict=True):
            if g.shape != t.shape or not np.isfinite(g).all():
                raise ValueError("Unexpected local derivative")
            t2, future = conditional(t, future, h, g)
            future -= np.max(future[t.any(1)])
            out.append(t2)
        origin = state.marginal[0][None, :]
        p = conditional(origin, future, 0.0, np.zeros_like(origin))[0][0]
        pairs = []
        for old, new in zip(state.pair, reversed(out), strict=True):
            joint = p[:, None] * new
            demand(np.array_equal(joint > 0, old > 0))
            pairs.append(joint)
            p = joint.sum(0)
    return Law(tuple(pairs))


def divergence(old, new):
    a = old.marginal[0]
    b = new.marginal[0]
    ok = a > 0
    demand(np.array_equal(ok, b > 0))
    total = a[ok] @ (np.log(a[ok]) - np.log(b[ok]))
    for w, t, q in zip(old.pair, old.forward, new.forward, strict=True):
        live = w > 0
        demand(np.array_equal(live, q > 0))
        total += (np.log(t[live]) - np.log(q[live])) @ w[live]
    demand(np.isfinite(total) and total >= -TOL * len(old.marginal))
    return max(0.0, float(total))


def extrapolate(state, info, desired):
    mean, expected = state.condition(info.steps)
    demand(abs(mean / info.rank - 1) < 2e-7 and np.isfinite(desired) and desired > 0)
    slopes = [np.where(g > 0, v - mean, 0.0) for g, v in zip(state.pair, expected, strict=True)]
    scale = -min(v.min(initial=0.0) for v in slopes)
    h = min(desired, 0.90 / scale) if scale > 0.0 else desired
    variance = 0.0
    out = []
    for g, v, a in zip(state.pair, slopes, info.steps, strict=True):
        out.append(g * (1.0 + h * v))
        variance += np.sum(g * v * (a - np.sum(g * a)))
    demand(variance >= -TOL * info.rank**2)
    return Law(out), h, max(0.0, float(variance))


@dataclass(frozen=True)
class Proposal:
    state: Law
    info: Result
    h: float
    accepted: bool
    invalid: bool
    quantity: float
    gain: float
    discrepancy: float


def step(design, state, info, mode, size):
    if mode not in CONTROLS or not 0 < size <= 1:
        raise ValueError("Check design control or step")
    h = size
    tol = TOL * info.rank
    if mode == "unit":
        new = info.update(state)
        result = design.measure(new)
        h = 1 / info.rank
        want = 0.0
    else:
        try:
            if mode == "add":
                new, h, slope = extrapolate(state, info, size)
                want = h * slope / 4
            else:
                new = tilt(state, info.steps, size)
                want = divergence(state, new) / (2 * h)
            result = design.measure(new)
        except (ArithmeticError, np.linalg.LinAlgError, ValueError):
            return Proposal(state, info, h, False, True, 0.0, 0.0, 0.0)
    got = result.logdet - info.logdet
    passed = bool(got >= want - tol)
    demand(np.isfinite(got + want) and (mode != "unit" or passed))
    if not passed:
        return Proposal(state, info, h, False, False, want, got, 0.0)
    return Proposal(new, result, h, True, False, want, got, max(0.0, want - got) / info.rank)


def trace(first, mode, moves=16):
    if type(moves) is not int or moves < 0 or mode not in CONTROLS:
        raise ValueError("Bad update settings")
    design = Design.on(first)
    state = first
    info = design.measure(first)
    h = len(first.marginal) / sum(np.count_nonzero(v) for v in first.marginal)
    yield Proposal(first, info, 0.0, False, False, 0.0, 0.0, 0.0)
    for _ in range(moves):
        change = step(design, state, info, mode, h)
        yield change
        state = change.state
        info = change.info
        h = min(1.0, change.h * (2 if change.accepted else 0.5))
