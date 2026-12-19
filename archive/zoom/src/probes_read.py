"""Exact field sampling, quantization and decisions for four paragraphs."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache

from .probes import STARS, corner, designs, dot, eye, gradients, left, mm, norm, reduce, star
from .probes import best as minimax

BITS = (4, 8, 12, 16)
DEPTHS = tuple(tuple(s for s in range(16) if s.bit_count() == k) for k in range(5))


@dataclass(frozen=True)
class Instrument:
    placement: str
    components: int
    rank: int
    matrix: list
    ls: list
    stable: list

    def algorithm(self, rule):
        if rule == "ls":
            return self.ls
        if rule == "minimax" and self.stable:
            return self.stable
        raise ValueError("Missing recovery map")

    def exact(self, target):
        return [dot(row, target) for row in self.matrix]


@lru_cache(maxsize=1)
def instruments():
    out = {}
    for key, pts in designs().items():
        a = gradients(pts)
        rank = len(reduce(a)[0])
        b = left(a)
        proj = mm(b, a)
        if mm(a, proj) != a or any(proj[i][j] != proj[j][i] for i in range(15) for j in range(i)):
            raise ArithmeticError("Expected orthogonal projection")
        c = []
        if rank == 15:
            if proj != eye(15):
                raise ArithmeticError("Left inverse required")
            c = star(STARS, True) if key == "corners" else minimax(a)
            if mm(c, a) != eye(15):
                raise ArithmeticError("Minimax recovery failed")
        out[key] = Instrument(key, len(a), rank, a, b, c)
    # First four observations have identical span to 65,537 sets. A component
    # restricted to the diagonal has degree <= 3. Use a basis of actual samples.
    pts = [(F(t, 65536),) * 4 for t in (0, 16384, 49152, 65536)]
    a = gradients(pts)
    b = left(a)
    if mm(b, a) != mm(out["d4"].ls, out["d4"].matrix):
        raise ArithmeticError("Diagonal subspace changed")
    out["d65537"] = Instrument("d65537", 4 * 65537, out["d4"].rank, a, b, [])
    return out


def quantize(x, bits, signed=True):
    """The signed quantizer has a zero level and two exactly represented endpoints."""
    if type(bits) is not int or bits < 2 or not (-(1 if signed else 0) <= x <= 1):
        raise ValueError("Check range and requested bits")
    h = (1 << (bits - int(signed))) - 1
    return F(round(x * h), h)


def readout(truth, reconstructed, bill):
    error = [abs(x - y) for x, y in zip(truth, reconstructed, strict=True)]
    data = dict(
        largest=float(max(error)),
        mae=float(sum(error[1:]) / 15),
        square=float(sum(v**2 for v in error[1:]) / 15),
        exact=int(not any(error)),
        outside=sum(x < 0 or x > 1 for x in reconstructed),
    )
    tasks = []
    for k, masks in enumerate(DEPTHS):
        top = max(truth[s] for s in masks)
        actual = {s for s in masks if truth[s] == top}
        estimated = max(reconstructed[s] for s in masks)
        ties = {s for s in masks if reconstructed[s] == estimated}
        decision = min(ties, key=lambda s: (bill[s], s))
        task = dict(
            changed=int(ties != actual),
            regret=float(top - truth[decision]),
            harmful=int(top > truth[decision]),
            adverse=float(top - min(truth[s] for s in ties)),
            avoidable=int(not ties & actual),
            size=k,
        )
        tasks.append(task)
        if k in (1, 2, 3):
            data[f"changed{k}"] = task["changed"]
            data[f"harmful{k}"] = task["harmful"]
            data[f"regret{k}"] = task["regret"]
            data[f"adverse{k}"] = task["adverse"]
    data.update(
        changed=max(t["changed"] for t in tasks),
        harmful=max(t["harmful"] for t in tasks),
        avoidable=max(t["avoidable"] for t in tasks),
        regret=sum(t["regret"] for t in tasks) / 3,
        adverse=sum(t["adverse"] for t in tasks) / 3,
        largest_regret=max(t["regret"] for t in tasks),
    )
    return data


def evaluate(truth, bill):
    if (
        len(truth) != 16
        or len(bill) != 16
        or not all(type(v) is F and 0 <= v <= 1 for v in truth)
        or min(bill) <= 0
    ):
        raise ValueError("Check bill and rational scores")
    anchor = truth[0]
    target = [x - anchor for x in truth[1:]]
    results = []
    for key, inst in instruments().items():
        vector = inst.exact(target)
        ls = inst.algorithm("ls")
        proj = [dot(row, vector) for row in ls]
        if inst.rank == 15 and proj != target:
            raise ArithmeticError("Exact probe reconstruction failed")
        if inst.exact(proj) != vector or dot(proj, proj) != dot(proj, target):
            raise ArithmeticError("Projection failed on actual scores")
        for b in (0, *BITS) if inst.rank == 15 or key == "d4" else (0,):
            quant = vector if not b else [quantize(x, b) for x in vector]
            for alg in ("ls", "minimax") if inst.stable and b else ("ls",):
                back = inst.algorithm(alg)
                values = proj if not b else [dot(row, quant) for row in back]
                gain = norm(back)
                if b:
                    bound = gain / (2 * ((1 << (b - 1)) - 1))
                    if max(abs(x - y) for x, y in zip(values, proj, strict=True)) > bound:
                        raise ArithmeticError("Quantization certificate failed")
                final = [anchor] + [anchor + x for x in values]
                results.append(
                    dict(
                        design=key,
                        components=inst.components,
                        lost=15 - inst.rank,
                        width=b,
                        bits=inst.components * b,
                        rule=alg,
                        amplification=float(gain) if key != "d65537" else None,
                        **readout(truth, final, bill),
                    )
                )
    for b in BITS:
        for alg in ("signed_delta", "unsigned_score"):
            direct = (
                [anchor + quantize(x, b) for x in target]
                if alg == "signed_delta"
                else [quantize(x, b, False) for x in truth[1:]]
            )
            results.append(
                dict(
                    design="direct",
                    components=15,
                    lost=0,
                    width=b,
                    bits=b * 15,
                    rule=alg,
                    amplification=1.0,
                    **readout(truth, [anchor, *direct], bill),
                )
            )
    return results


def validate_corners():
    """Orbit-independent check that the five stars are actual corner derivatives."""
    a = gradients(tuple(map(corner, STARS)))
    for i, row in enumerate(a):
        s, j = STARS[i // 4], i % 4
        low = s & ~(1 << j)
        high = low | (1 << j)
        if row != [int(k == high) - int(k == low) for k in range(1, 16)]:
            raise ArithmeticError("Incorrect corner components")
