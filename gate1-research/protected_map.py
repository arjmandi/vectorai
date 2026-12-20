"""Interventions on trusted local decisions. Keep changes at other rows measurable."""

import torch
from relation_law import DEPTH, STEPS, TEMPER, Flow

RULES = ("single", "frozen", "stack", "deep", "tied", "field")
VARIANTS = ("free", "last", "protect", "hold")


def region(scores, local, valid, compatible):
    if any(x.shape != scores.shape for x in (local, valid, compatible)) or scores.ndim != 2:
        raise ValueError("Incompatible geometry")
    if not valid.any(dim=1).all() or not torch.isfinite(scores[valid]).all():
        raise ValueError("Missing or nonfinite local evidence")
    if (compatible & ~valid).any():
        raise ValueError("Invalid agreement")
    top = scores.masked_fill(~valid, -torch.inf).argmax(1, keepdim=True)
    probability = local.gather(1, top)
    excess = scores.gather(1, top) - scores
    competitors = valid.clone().scatter_(1, top, False)
    separation = ((probability > local) & (excess > 0)) | ~competitors
    trusted = (compatible.sum(1, keepdim=True) == 1) & compatible.gather(1, top)
    fixed = separation.all(1, keepdim=True) & trusted & competitors.any(1, keepdim=True)
    gap = torch.where(competitors, excess, torch.zeros_like(excess))
    return top, fixed, gap


def limit(scores, top, fixed, gap):
    safe = scores.gather(1, top) - gap * 0.5
    return torch.where(fixed, torch.minimum(scores, safe), scores)


def terminal(q, top, fixed):
    return torch.where(fixed[:, 0], top[:, 0], q.argmax(1))


def rk_weights(h):
    if not 0 < h <= 1:
        raise ValueError("Step must be in (0,1]")
    factor = h / 6
    return (
        1 - h + h * h / 2 - h**3 / 6 + h**4 / 24,
        factor * (1 - h + h * h / 2 - h**3 / 4),
        factor * (2 - h + h * h / 2),
        factor * (2 - h),
        factor,
    )


def residual(probability, top, fixed, gap):
    # Equivalent odds test with a nonpositive exponent to avoid overflow.
    cap = probability.gather(1, top) * torch.exp(-0.5 * gap)
    bad = (probability - cap).masked_fill(~fixed, 0)
    return float(bad.max().clamp_min(0))


class Protected(Flow):
    def __init__(self, pkt, p, public, compatible, *, dtype=torch.float32):
        super().__init__(pkt, p, public, dtype=dtype)
        scores = self.like + public[2][self.g].to(dtype) * TEMPER
        self.top, self.fixed, self.gap = region(scores, self.local, self.valid, compatible)
        self.operation = "free"

    def target(self, q, *, copy=True, content=True):
        if not copy or not content:
            raise ValueError("Both nonlocal components are required")
        if self.operation in ("free", "last", "hold"):
            z = super().target(q)
            return torch.where(self.fixed, self.local, z) if self.operation == "hold" else z
        if self.operation != "protect":
            raise ValueError("Unknown intervention")
        self.calls += 1
        scores = self.like + self.prior(q).clamp_min(1.0e-30).log()
        scores = scores + self.weight * self.message(q)
        clipped = limit(scores, self.top, self.fixed, self.gap)
        return clipped.masked_fill(~self.valid, -torch.inf).softmax(-1)

    def evaluate(self, rule, operation, *, steps=STEPS, depth=DEPTH):
        if rule not in RULES or operation not in VARIANTS:
            raise ValueError("Unknown map or intervention")
        if rule == "field":
            rk_weights(depth / steps)
        self.operation = operation
        self.calls = 0
        q = self.solve(rule, steps, depth)
        if not torch.isfinite(q).all() or q.min() < -1e-6 or (q.sum(1) - 1).abs().max() > 1e-5:
            raise ValueError("Invalid endpoint")
        ids = terminal(q, self.top, self.fixed) if operation == "last" else q.argmax(1)
        reversal = ((ids != self.top[:, 0]) & self.fixed[:, 0]).sum().item()
        bound = (
            residual(q, self.top, self.fixed, self.gap)
            if operation in ("protect", "hold")
            else None
        )
        return ids, q, dict(reversals=reversal, excess=bound, calls=self.calls)
