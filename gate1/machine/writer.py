"""One-pass architecture dispatch and equation generation from embedding states."""

from dataclasses import dataclass

import numpy as np

from . import packet, tree
from .assets import parameters
from .attributes import features
from .profiles import WEIGHTS, profile

RIDGE = 10.0
RULES = ("fixed", "purpose", "content", "joint")
FAMILIES = (*packet.FAMILIES, "tree")


@dataclass(frozen=True)
class Candidate:
    family: str
    flags: int
    rate: int

    def __post_init__(self):
        if (
            self.family not in FAMILIES
            or not 0 <= self.flags < (2 if self.family == "tree" else 16)
            or self.rate not in (3, 4)
        ):
            raise ValueError("Invalid candidate")

    def budget(self, cap):
        return packet.HEADER.size + (cap - packet.HEADER.size) * self.rate // 4

    @property
    def code(self):
        return f"{self.family}-{self.flags:02d}"

    @property
    def key(self):
        return f"{self.code}-{self.rate}"


def library(family):
    return [Candidate(family, f, r) for r in (3, 4) for f in range(2 if family == "tree" else 16)]


def propose(h, design, weights):
    groups = packet.groups(len(h))
    x = np.zeros((groups * packet.BLOCK, packet.WIDTH))
    x[: len(h)] = h
    x = x.reshape(groups, -1)
    if design.hierarchy:
        x = (packet.HAAR @ x.reshape(-1, 4, x.shape[1])).reshape(groups, -1)
    v = np.tanh(2 * x @ weights["in"] + weights["b0"])
    return v @ weights["out"] + weights["b1"]


def generate(h, cap, candidate, purpose, bank=None):
    if h.ndim != 2 or h.shape[1] != packet.WIDTH or not np.isfinite(h).all():
        raise ValueError("Expected finite projected states")
    use = profile(purpose).index
    budget = candidate.budget(cap)
    if candidate.family == "tree":
        table = parameters(candidate.code, "reader") if bank is None else bank
        return tree.write(h, budget, candidate.flags, use, table["table"])
    design = packet.Design(candidate.family, candidate.flags)
    weights = parameters(candidate.code, "writer") if bank is None else bank
    logits = propose(h, design, weights)
    _, active = packet.masks(len(h), budget, design.hierarchy)
    signs = np.where(logits >= 0, 1, -1) * active
    return packet.write(signs, len(h), budget, design, use)


def fit(x, loss, penalty=RIDGE):
    """Learn candidate differences on development collections [text,candidate,target]."""
    x = np.asarray(x, float)
    loss = np.asarray(loss, float)
    if x.ndim != 2 or loss.ndim != 3 or len(loss) != len(x) or loss.shape[-1] != WEIGHTS.shape[-1]:
        raise ValueError("Invalid development array")
    if not np.isfinite(x).all() or not np.all((0 <= loss) & (loss <= 1)) or penalty <= 0:
        raise ValueError("Invalid regression values")
    mu = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1
    x = (x - mu) / scale
    target = loss - loss.mean(axis=1, keepdims=True)
    offsets = target.mean(axis=0)
    residual = (target - offsets).reshape(len(x), -1)
    slopes = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ residual)
    return dict(mu=mu, scale=scale, offsets=offsets, slopes=slopes)


def choose(x, policy, purpose, rule="joint"):
    if rule not in RULES:
        raise ValueError("Unknown selector")
    offset = policy["offsets"]
    w = profile(purpose).vector() if rule in ("purpose", "joint") else WEIGHTS.mean(axis=0)
    risk = offset @ w
    if rule in ("content", "joint"):
        z = (x - policy["mu"]) / policy["scale"]
        risk = risk + (z @ policy["slopes"]).reshape(offset.shape) @ w
    if not np.isfinite(risk).all():
        raise ValueError("Cannot predict risk")
    return int(risk.argmin())


def dispatch(h, cap, purpose, family, policy, readout, rule="joint"):
    candidates = library(family)
    if len(candidates) != len(policy["offsets"]):
        raise ValueError("Wrong number of candidates")
    x = features(h, cap, readout) if rule in ("content", "joint") else None
    candidate = candidates[choose(x, policy, purpose, rule)]
    return candidate, generate(h, cap, candidate, purpose)
