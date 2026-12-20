"""Direct residual attention laws with matched low-order feedback, independent of history."""

import math

from prior_equation import step

# First and second moments of 1-exp(-s) for density exp(s)/(e-1), 0<=s<=1.
MU = 1 - 1 / math.expm1(1)
MU2 = (math.e - 1 / math.e - 2) / math.expm1(1)
NU = 1 - 1.5 / math.expm1(1)
INNER = NU / MU
OUTER = MU2 / MU
MIX = MU**2 / MU2
REFERENCE = (
    "restart_force",
    "reset_force",
    "restart_phase_force",
    "restart_single",
    "restart_stack",
)
LAYERS = (
    "pair",
    "pair_half",
    "pair_full",
    "triple",
    "triple_half",
    "chain4",
    "chain8",
    "equal",
    "reverse",
)
NEW = REFERENCE + LAYERS


def static(transfer, z0, name):
    """Fixed affine skips and shared nonlinear layers. Each message sees all sites."""
    if name not in LAYERS:
        raise ValueError("Unspecified network")
    f = transfer(z0)
    if name == "triple":
        x = transfer(z0 + INNER * (f - z0))
        y = transfer(z0 + OUTER * (x - z0))
        return f + MIX * (y - f)
    if name in ("equal", "reverse"):
        # Same path as eight tied steps. Average the eight raw messages either
        # uniformly or with larger weights on earlier messages.
        s = z0
        r = math.exp(-1 / 8)
        out = 0.0
        norm = 0.0
        for j in range(8):
            msg = transfer(s) if j else f
            weight = r**j if name == "reverse" else 1.0
            out = out + weight * msg
            norm += weight
            s = s + (1 - r) * (msg - s)
        return out / norm
    n = dict(triple_half=3, chain4=4, chain8=8).get(name, 2)
    a = dict(pair_half=0.5, triple_half=0.5, pair_full=1.0).get(name, MU)
    for _ in range(1, n):
        f = transfer(z0 + a * (f - z0))
    return f


def predict(m, name, z, obs):
    if name in REFERENCE:
        return step(m, name, z, obs)
    return static(lambda x: m.transfer(x, obs), m.start, name)
