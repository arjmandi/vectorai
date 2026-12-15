"""Allocate coordinates for the actual shape and debias a rounded passage response."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import solve

from .carriers_fit import Writer, lookup, scalar
from .compass import BITS, Packet, compress, expand
from .compass_fit import Weights, moments, top8

PENALTIES = {"10": 10.0, "1": 1.0, "01": 0.1, "flat": None}


@dataclass(frozen=True, order=True)
class Alternative:
    mode: str
    bits: int
    fit: str
    penalty: str
    intercept: bool

    @property
    def key(self):
        return f"{self.mode}-{self.bits:02d}-{self.fit}-{self.penalty}-{int(self.intercept)}"

    def groups(self):
        if self.mode == "max":
            return ("maximum",)
        families = ["field"]
        if self.penalty == "flat":
            families.append("no_deviation")
            if self.fit == "weighted" and not self.intercept:
                families.append("precision")
        return tuple(families)


def menu():
    for mode, bits in product(("tilt", "max"), BITS):
        for fit in ("unit", "weighted"):
            yield Alternative(mode, bits, fit, "flat", False)
        for fit, reg in product(("unit", "weighted", "learned"), PENALTIES):
            yield Alternative(mode, bits, fit, reg, True)


MENU = {s.key: s for s in menu()}
EARLIER = Alternative("tilt", 16, "weighted", "flat", False)


def decide(a, b):
    if a.keys() != MENU.keys() or b.keys() != MENU.keys():
        raise ValueError("Missing validation arm")
    best = {}
    for k, spec in MENU.items():
        score = (a[k] + b[k]) / 2
        if not np.isfinite(score):
            raise ValueError("Invalid utility")
        for arm in spec.groups():
            if arm not in best or (-score, k) < best[arm]:
                best[arm] = (-score, k)
    return {arm: MENU[pair[1]] for arm, pair in best.items()}


def centered(a):
    return a - a.mean(axis=0)


class Correction:
    """Profile three scalar families using one solve for all addresses."""

    def __init__(self, x, ref, word, a, b):
        if (
            x.ndim != 2
            or len(x) != len(ref)
            or ref.shape != word.shape
            or a.shape != b.shape
            or a.shape != (ref.shape[1], x.shape[1])
            or not x.size
        ):
            raise ValueError("Matched coordinates required")
        self.x = centered(x)
        self.y = centered(ref - x @ a.T)
        self.f = centered(word - x @ b.T)
        self.a, self.b = a, b
        self.avg_x, self.avg_y, self.avg_f = (z.mean(axis=0) for z in (x, ref, word))

    def solve(self, rho, eta=1e-5):
        if (rho is not None and rho <= 0) or eta <= 0:
            raise ValueError("Invalid penalty")
        n = len(self.x)

        def dot(y, z):
            return np.einsum("ij,ij->j", y, z)

        num, den = dot(self.f, self.y), dot(self.f, self.f)
        if rho is None:
            v, w = self.a, self.b
        else:
            c = self.x.T @ self.y
            d = self.x.T @ self.f
            system = self.x.T @ self.x + n * rho * np.eye(self.x.shape[1])
            g, h = np.hsplit(solve(system, np.hstack((c, d)), assume_a="pos"), 2)
            v, w = self.a + g.T, self.b + h.T
            num -= dot(d, g)
            den -= dot(d, h)
        if den.min() < -1e-9:
            raise ArithmeticError("Nonpositive projection residual")
        lam = np.clip((num + n * eta) / (np.maximum(den, 0) + n * eta), 0, 2)
        return v, w, lam

    def fit(self, spec, solution, weighted):
        v, w, learned = solution
        lam = {"unit": np.ones(len(v)), "weighted": weighted, "learned": learned}[spec.fit]
        coeff = v - lam[:, None] * w
        if spec.intercept:
            scale, raw = compress(coeff, spec.bits)
            deployed = expand(scale, raw, spec.bits, coeff.shape[1])
            used = lam.astype("<f2").astype(float)
            bias = self.avg_y - used * self.avg_f - deployed @ self.avg_x
        else:
            bias = np.zeros(len(v))
        return Weights(coeff, bias, lam)


class Fit:
    def __init__(self, table, values, ids, ptr, probes, dev=None):
        self.shared = table
        self.digest = table.digest()
        self.w = Writer(table, values, ids, ptr, probes, dev=dev, panels=("book",))
        self.plan = self.w.plans[True]
        self.shape = shape(self.plan)
        self.a = self.w.stats.center
        self.b = moments(ids, ptr, table.table).center

    def candidates(self, desired):
        if not desired:
            raise ValueError("Empty search")
        for item, r in desired:
            if not 0 < r <= self.shape[item.bits] or r % 8:
                raise ValueError("Unaffordable shape")
        task = self.w
        sl = slice(0, task.count)
        u, y = task.u[sl], task.y[sl]
        x = u @ self.shared.query
        focus = top8(y)
        residual = y - u @ self.a.T
        word = u @ self.b.T
        for mode in sorted({s.mode for s, _ in desired}):
            f = lookup(task.u, self.shared.table, task.ids, task.ptr, [mode])[mode]
            holdout = task.pool(f) if task.dev is not None else None
            weighted = scalar(residual, f[sl] - word, focus)
            for r in sorted({r for s, r in desired if s.mode == mode}):
                group = sorted(item for item, width in desired if item.mode == mode and width == r)
                d = self.shared.dual[:, :r]
                model = Correction(x[:, :r], y, f[sl], self.a @ d, self.b @ d)
                for penalty in sorted({s.penalty for s in group}):
                    result = model.solve(PENALTIES[penalty])
                    for item in group:
                        if item.penalty != penalty:
                            continue
                        params = model.fit(item, result, weighted)
                        # Match the order of arithmetic of the original analytic implementation.
                        if not item.intercept and item.penalty == "flat":
                            params = Weights(
                                (self.a - params.lam[:, None] * self.b) @ d, params.bias, params.lam
                            )
                        blob = params.write(self.plan, mode, item.bits)
                        if task.dev is not None:
                            grades = task.evaluate(blob, self.shared, self.digest, holdout)
                        else:
                            packet = Packet.read(blob, self.shared, self.digest)
                            if packet.coef.shape != params.coef.shape:
                                raise ArithmeticError("Wrong deployment shape")
                            grades = {}
                        row = dict(
                            candidate=item.key,
                            width=r,
                            bytes=len(blob),
                            avg_lambda=float(params.lam.mean()),
                            mean_bias=float(np.abs(params.bias).mean()),
                            **grades,
                        )
                        yield item, r, row, blob
                del model
            del f


def shape(plan):
    return {b: plan.room(b) for b in BITS}


def wanted(geometry):
    return {(spec, d[spec.bits]) for spec in MENU.values() for d in geometry}
