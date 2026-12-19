"""Train an attention equation with value products and storage counted independently."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .tangent import Memory, Signal, features
from .tangent_choice import RIDGES


@dataclass(frozen=True)
class Arm:
    name: str
    n: int
    strengths: tuple
    field: bool = False

    @property
    def products(self):
        return self.n * len(self.strengths) * (1 + int(self.field))


ARMS = (
    Arm("center", 1024, (1.0, 1.5)),
    Arm("slope", 1024, (1.0, 1.5), True),
    Arm("ends", 1024, (1.0, 2.0)),
    Arm("tangent", 1024, (1.0, 2.0), True),
    Arm("four", 1024, (0.75, 1.0, 1.5, 2.0)),
    Arm("close", 1024, (0.9375, 1.0625, 1.4375, 1.5625)),
    Arm("more", 2048, (1.0, 2.0)),
    Arm("ordinary", 4096, (1.0,)),
)
VALID = Arm("validation", 512, (1.0, 2.0))
FORMATS = {128: "f", 256: "e"}


def schedule(arms):
    needs = {}
    for arm in arms:
        for t in arm.strengths:
            n, deriv = needs.get(t, (0, 0))
            needs[t] = max(n, arm.n), max(deriv, arm.n if arm.field else 0)
    return dict(sorted(needs.items()))


def teacher(q, source, needs, block=32):
    if (
        np.any(source.b != 0)
        or not needs
        or block < 1
        or any(not (0 <= d <= n <= len(q) and n > 0 and t > 0) for t, (n, d) in needs.items())
    ):
        raise ValueError("Check calibration requests")
    k = source.k.astype(float, copy=False)
    v = source.v.astype(float, copy=False)
    values = {
        t: Signal(np.empty((n, v.shape[1])), np.empty(n), np.empty((d, v.shape[1])), np.empty(d))
        for t, (n, d) in needs.items()
    }
    for i in range(0, max(n for n, _ in needs.values()), block):
        x = q[i : i + block].astype(float) @ k.T
        x *= 1 / math.sqrt(q.shape[1])
        high = x.max(axis=1)
        x -= high[:, None]
        work = np.empty_like(x)
        for t, (n, deriv) in needs.items():
            if i >= n:
                continue
            value = values[t]
            count = min(n - i, len(x))
            pick = slice(i, i + count)
            a = work[:count]
            np.multiply(x[:count], t, out=a)
            np.exp(a, out=a)
            norm = a.sum(axis=1)
            value.z[pick] = t * high[:count] + np.log(norm)
            a /= norm[:, None]
            value.y[pick] = a @ v
            if i < deriv:
                d = min(count, deriv - i)
                subset = slice(i, i + d)
                g = a[:d]
                g *= x[:d]
                mu = g.sum(axis=1)
                value.slope[subset] = t * (mu + high[:d])
                value.d[subset] = t * (g @ v - mu[:, None] * value.y[subset])
    for out in values.values():
        if not all(np.isfinite(a).all() for a in out.as_tuple()):
            raise ArithmeticError("Invalid teacher response")
    return values


def inputs(q, computed, arm):
    states = [computed[t] for t in arm.strengths]
    nq = np.concatenate([q[: arm.n] * t for t in arm.strengths])

    def stack(name):
        group = [getattr(s, name)[: arm.n] for s in states]
        if any(len(x) != arm.n for x in group):
            raise ValueError("Required observation missing")
        return np.concatenate(group)

    return nq, Signal(
        stack("y"),
        stack("z"),
        stack("d") if arm.field else None,
        stack("slope") if arm.field else None,
    )


class OutputFit:
    def __init__(self, q, m, target):
        p, _, _, _ = features(q, m)
        self.m = m
        self.g = p.T @ p
        self.prior = m.v.astype(float)
        self.b = p.T @ (target.y - p @ self.prior)

    def fit(self, penalty):
        if penalty <= 0:
            raise ValueError("Nonpositive ridge")
        a = self.g.copy()
        a.flat[:: len(a) + 1] += penalty * (a.trace() / len(a))
        v = self.prior + cho_solve(cho_factor(a, check_finite=False), self.b, check_finite=False)
        return Memory(self.m.k, self.m.b, v)


def final(mem, size):
    if size not in FORMATS or len(mem.k) != size:
        raise ValueError("Unsupported memory")
    return mem.cast(FORMATS[size])


@dataclass(frozen=True)
class Score:
    name: str
    width: int
    arm: str
    field: bool
    step: int
    penalty: float
    inner: float
    strong: float
    first_z: float
    second_z: float
    mem: Memory

    @property
    def loss(self):
        return 0.5 * (self.inner + self.strong + 0.05 * (self.first_z + self.second_z))

    @property
    def key(self):
        return self.loss, self.name

    def record(self):
        return dict(
            name=self.name,
            width=self.width,
            arm=self.arm,
            field=int(self.field),
            step=self.step,
            penalty=self.penalty,
            ordinary_rel2=self.inner,
            strong_rel2=self.strong,
            ordinary_mass2=self.first_z,
            strong_mass2=self.second_z,
            loss=self.loss,
        )


def losses(arm, m, step, q, target, dev, truth):
    size = len(m.k)
    key = final(m, size)
    p, _, z, _ = features(dev, key)
    if len(dev) % 2:
        raise ValueError("Unequal validation panels")
    z1, z2 = np.mean((z - truth.z).reshape(2, -1) ** 2, axis=1)
    norm = np.maximum(np.sum(truth.y.reshape(2, -1) ** 2, axis=1), 1.0e-30)

    def score(penalty, mem):
        deployed = final(mem, size)
        err = p @ deployed.v.astype(float) - truth.y
        a, b = np.sum(err.reshape(2, -1) ** 2, axis=1) / norm
        name = f"{arm.name}_{size}_{step}_" + ("raw" if penalty < 0 else f"r{penalty:g}")
        return Score(name, size, arm.name, arm.field, step, penalty, a, b, z1, z2, deployed)

    reg = OutputFit(q, m, target)
    return [score(-1, key), *[score(a, reg.fit(a)) for a in RIDGES]]


def select(candidates):
    if not candidates or len({c.name for c in candidates}) != len(candidates):
        raise ValueError("No candidates or repeated candidate name")

    def take(width=None, arm=None, step=None, field=None, raw=None):
        rows = [
            c
            for c in candidates
            if (width is None or c.width == width)
            and (arm is None or arm == c.arm)
            and (step is None or step == c.step)
            and (field is None or field == c.field)
            and (raw is None or raw == (c.penalty < 0))
        ]
        if not rows:
            raise ArithmeticError("Missing validation choice")
        return min(rows, key=lambda c: c.key)

    out = {"direct": take(field=False)}
    for t in FORMATS:
        out["direct" + str(t)] = take(width=t, field=False)
        out["field" + str(t)] = take(width=t, field=True)
        for arm in ARMS:
            out[arm.name + str(t)] = take(width=t, arm=arm.name)
            out["fixed_" + arm.name + str(t)] = take(width=t, arm=arm.name, step=512, raw=False)
        out["split" + str(t)] = take(width=t, step=0, raw=True)
        out["ridge" + str(t)] = take(width=t, step=0, raw=False)
    return out
