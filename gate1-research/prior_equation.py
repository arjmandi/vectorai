"""Deployment-only interventions on a centered log prior. No experiment data."""

import math

from sign_refresh import PROGRAMS

ORIGINAL = (
    "single",
    "matched",
    "field",
    "force",
    "phase",
    "phase_force",
    "tied",
    "tied_force",
    "reset",
    "reset_force",
    "frozen",
    "stack",
    "prior",
)

PROBES = ORIGINAL + tuple(
    "restart_" + m for m in ("single", "matched", "field", "force", "phase", "phase_force", "stack")
)


def retention(method, t=1.0, n=2):
    if t <= 0 or n < 1:
        raise ValueError("Invalid span")
    if method == "field":
        h = t / n
        r = 1 - h + h * h / 2 - h**3 / 6 + h**4 / 24
        return r**n
    if method in ("phase", "tied", "reset", "frozen"):
        return math.exp(-t)
    if method in ("single", "stack"):
        return 0.0
    raise ValueError("Unknown homogeneous component")


def extract(raw, old, r):
    if not 0 <= r < 1:
        raise ValueError("Cannot extract a convexly weighted forcing")
    return (raw - r * old) / (1 - r)


def step(m, method, z, obs):
    if method.startswith("restart_") and method in PROBES:
        return step(m, method.removeprefix("restart_"), m.start, obs)
    if method == "matched":
        # Identical carry to a two-step RK4 field. Freeze the forcing at entry.
        r = retention("field")
        return r * z + (1 - r) * m.transfer(z, obs)
    if method in PROGRAMS:
        return m.advance(method, z, obs)
    if method not in PROBES:
        raise ValueError("Unknown intervention")
    law = "field" if method == "force" else method.removesuffix("_force")
    raw = m.advance(law, z, obs)
    return extract(raw, m.start if law == "reset" else z, retention(law))
