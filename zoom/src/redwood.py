"""Centered adjacent-marginal ascent, an audit of uncentered arithmetic and a matched trace."""

from dataclasses import dataclass

import numpy as np

from .hickory import Design, Law, _divide
from .juniper import TOL, Proposal, demand, divergence, step, tilt

RULES = ("unit", "center", "exp", "hybrid")
EXCEPTIONS = (ArithmeticError, np.linalg.LinAlgError, ValueError)


@dataclass(frozen=True)
class Direction:
    """Velocity divided by edge mass. Its expectation is zero at each transition."""

    scores: tuple
    scale: float
    variance: float
    drift: float

    def clip(self, desired):
        if not np.isfinite(desired) or desired <= 0:
            raise ValueError("Invalid trial step")
        return min(desired, 0.9 / self.scale) if self.scale > 0 else desired

    def pairs(self, state, h):
        return tuple(v * (1.0 + h * a) for v, a in zip(state.pair, self.scores, strict=True))


def centered(state, info):
    """Shift by E[g_t] *before* conditioning, then remove the remaining rounding residual."""
    local = tuple(a - np.sum(a * g) for a, g in zip(info.steps, state.pair, strict=True))
    mean, expected = state.condition(local)
    if not np.isfinite(mean) or abs(mean) > 2e-10 * info.rank:
        raise ArithmeticError("Nonzero centered score")
    slopes = []
    mass = scale = variance = 0.0
    for g, v, a in zip(state.pair, expected, local, strict=True):
        u = np.where(g > 0, v - mean, 0.0)
        flow = g * u
        mass = max(mass, abs(float(flow.sum())))
        scale = max(scale, -float(u.min(initial=0.0)))
        variance += float(np.sum(flow * a))
        slopes.append(u)
    if not np.isfinite(mass + variance + scale) or mass > 2e-10 or variance < -TOL * info.rank**2:
        raise ArithmeticError("Invalid centered velocity")
    return Direction(tuple(slopes), scale, max(0.0, variance), mass)


def consistent(changed, previous):
    """Reassemble the same probabilities through conditionals. Reject any material repair."""
    result = []
    marginal = changed[0].sum(1) / changed[0].sum()
    magnitude = 0.0
    for pair, old in zip(changed, previous.pair, strict=True):
        if (pair < 0).any() or not np.array_equal(pair > 0, old > 0):
            raise ArithmeticError("Lost support")
        joint = marginal[:, None] * _divide(pair, pair.sum(1, keepdims=True))
        err = float(np.max(np.abs(joint - pair)))
        # Guard a small positive entry as well as the largest absolute discrepancy.
        if (
            not np.isfinite(joint).all()
            or not np.array_equal(joint > 0, old > 0)
            or err > 2e-10
            or np.any(np.abs(joint - pair) > 2e-9 * pair)
        ):
            raise ArithmeticError("Changes exceed rounding tolerance")
        magnitude = max(magnitude, err)
        result.append(joint)
        marginal = joint.sum(0)
    return Law(result), magnitude


def accepted(state, info, next_state, new, h, required):
    got = new.logdet - info.logdet
    demand(np.isfinite(got + required))
    if got < required - TOL * info.rank:
        return Proposal(state, info, h, False, False, required, got, 0.0)
    return Proposal(
        next_state, new, h, True, False, required, got, max(0.0, required - got) / info.rank
    )


@dataclass(frozen=True)
class Audit:
    move: Proposal
    attempted: float
    reason: str = "ok"
    drift: float = 0.0
    correction: float = 0.0


def stable(design, state, info, desired):
    h = desired
    where = "center"
    drift = correction = 0.0
    try:
        field = centered(state, info)
        h = field.clip(desired)
        drift = field.drift
        where = "consistent"
        trial, correction = consistent(field.pairs(state, h), state)
        where = "measure"
        new = design.measure(trial)
        where = "ascent"
        move = accepted(state, info, trial, new, h, h * field.variance / 4)
    except EXCEPTIONS as exc:
        move = Proposal(state, info, h, False, True, 0.0, 0.0, 0.0)
        return Audit(move, h, where + "." + type(exc).__name__ + "." + str(exc), drift, correction)
    return Audit(move, h, "ok" if move.accepted else "gain", drift, correction)


def original(design, state, info, mode, desired):
    """Replay the earlier trial. Distinguish the attempted h from the one returned on error."""
    if mode == "unit":
        value = step(design, state, info, mode, desired)
        return Audit(value, value.h)
    if mode not in ("add", "exp") or not 0 < desired <= 1:
        raise ValueError("Unknown reference")
    attempted = returned = desired
    drift = 0.0
    where = "initialize"
    try:
        if mode == "add":
            where = "condition"
            mean, expected = state.condition(info.steps)
            demand(abs(mean / info.rank - 1) < 2e-7)
            slopes = [
                np.where(g > 0, v - mean, 0.0) for g, v in zip(state.pair, expected, strict=True)
            ]
            scale = -min(v.min(initial=0.0) for v in slopes)
            if scale > 0.0:
                attempted = min(desired, 0.90 / scale)
            variance = 0.0
            out = []
            for g, v, a in zip(state.pair, slopes, info.steps, strict=True):
                out.append(g * (1.0 + attempted * v))
                variance += np.sum(g * v * (a - np.sum(g * a)))
                drift = max(drift, abs(float(np.sum(g * v))))
            demand(variance >= -TOL * info.rank**2)
            where = "marginals"
            trial = Law(out)
            returned = attempted
            need = attempted * max(0.0, float(variance)) / 4
        else:
            where = "tilt"
            trial = tilt(state, info.steps, desired)
            where = "divergence"
            need = divergence(state, trial) / (2 * desired)
        where = "measure"
        new = design.measure(trial)
    except EXCEPTIONS as exc:
        move = Proposal(state, info, returned, False, True, 0.0, 0.0, 0.0)
        return Audit(move, attempted, where + "." + type(exc).__name__ + "." + str(exc), drift)
    move = accepted(state, info, trial, new, returned, need)
    return Audit(move, attempted, "ok" if move.accepted else "gain", drift)


def sequence(first, rule, n=32, replay=False):
    if rule not in (("unit", "add", "exp") if replay else RULES) or type(n) is not int or n < 0:
        raise ValueError("Trial specification")
    design = Design.on(first)
    state = first
    info = design.measure(first)
    init = len(first.marginal) / sum(np.count_nonzero(v) for v in first.marginal)
    h = init
    yield 0.0, Audit(Proposal(first, info, 0.0, False, False, 0.0, 0.0, 0.0), 0.0, "initial")
    for j in range(1, n + 1):
        method = rule
        if rule == "hybrid":
            method = "center" if j <= 2 else "exp"
            if j == 3:
                h = init
        if replay:
            entry = original(design, state, info, method, h)
        elif method == "center":
            entry = stable(design, state, info, h)
        else:
            move = step(design, state, info, method, h)
            code = "ok" if move.accepted else "invalid" if move.invalid else "gain"
            entry = Audit(move, move.h, code)
        yield h, entry
        change = entry.move
        state = change.state
        info = change.info
        h = min(1.0, change.h * (2 if change.accepted else 0.5))
