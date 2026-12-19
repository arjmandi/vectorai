"""Replay each paid decision and bill only the blocks needed under that rule."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .spine_law import Arithmetic
from .velocity_fit import DEPTHS, RISKS, offers
from .velocity_risk import Tail, allocate, fixed, stream

QWEN = Arithmetic()
STOPS = DEPTHS + (QWEN.layers,)
RESERVES = {"greedy": 0.0, "half": 0.5, "limit": 1.0}
FOUR = 64 * QWEN.hidden
VOCAB = QWEN.vocab * QWEN.hidden


def layer_bill(q):
    n = q.length.astype(np.int64)
    return n * QWEN.dense + QWEN.pair * (n * q.prefix + n * (n + 1) // 2)


def head_charge(gate):
    # Evaluate an affine readout only when present. Its intercept and confidence use no matmul.
    if gate.model is None:
        return FOUR
    return gate.model.elements - 4 + int(gate.model.shift) * FOUR


def charges(gates, together):
    if any(g.stop != d for g, d in zip(gates, DEPTHS, strict=True)):
        raise ValueError("Check depths")
    if gates[0].method == "history":
        if together:
            vals = np.cumsum([g.model.elements - 4 for g in gates])
        else:
            vals = np.array([g.model.elements - 4 for g in gates])
        return vals + FOUR * np.array(DEPTHS, dtype=np.int64)
    terms = np.array([head_charge(g) for g in gates], dtype=np.int64)
    return np.cumsum(terms) if together else terms


@dataclass(frozen=True)
class Policy:
    method: str
    kind: str
    level: int
    risk: float

    @property
    def name(self):
        return f"{self.method}_{self.kind}_{self.level}_{round(self.risk * 100)}"


@dataclass(frozen=True)
class Outcome:
    config: Policy
    logits: np.ndarray
    stop: np.ndarray
    cost: np.ndarray
    exposure: float = 0.0
    debit: float = 0.0


def bill(q, gates, at):
    # A query released in the first block pays for every earlier offered readout.
    n = len(DEPTHS)
    if at.shape != q.length.shape or at.min() < 0 or at.max() > n:
        raise ValueError("Invalid stop choice")
    costs = charges(gates, True)
    depth = np.asarray(STOPS)[at]
    work = layer_bill(q) * depth + np.append(costs, costs[-1] + VOCAB)[at]
    return depth, work


def certificate(tail, scores, at):
    n = len(at)
    i = np.where(at < len(DEPTHS))[0]
    if not len(i):
        return 0.0, 0.0
    low = float(scores[i, at[i]].min())
    if len(i) > tail.available(n, low):
        raise ArithmeticError("Exit exposure too large")
    frac = len(i) / n
    return frac, float((tail.charge(low) / tail.scale + frac) / (tail.count + 1))


def propose(q, models, tails):
    seq = offers(q, models)
    m = models[0].method
    n = len(q.length)
    layer = layer_bill(q)
    costs = charges(models, False)
    everything = np.concatenate((seq.logits, q.final[:, None]), axis=1)
    ids = np.arange(n)
    for j, d in enumerate(DEPTHS):
        yield Outcome(
            Policy(m, "stop", d, 0.0), seq.logits[:, j], np.full(n, d, int), layer * d + costs[j]
        )
    for risk, tail in tails.items():
        modes = {"whole": fixed(tail, seq.scores)}
        modes.update({k: stream(tail, seq.scores, v) for k, v in RESERVES.items()})
        for category, at in modes.items():
            stop, charge = bill(q, models, at)
            answer = everything[ids, at]
            yield Outcome(
                Policy(m, category, 0, risk),
                answer,
                stop,
                charge,
                *certificate(tail, seq.scores, at),
            )
        for j, d in enumerate(DEPTHS):
            savings = layer * (QWEN.layers - d) + VOCAB
            chosen, _ = allocate(tail, seq.scores[:, j], savings.tolist())
            at = np.full(n, len(DEPTHS), int)
            at[list(chosen)] = j
            answer = everything[ids, at]
            stop = np.asarray(STOPS)[at]
            work = layer * stop + costs[j] + VOCAB * (stop == QWEN.layers)
            yield Outcome(
                Policy(m, "queue", d, risk), answer, stop, work, *certificate(tail, seq.scores, at)
            )


def budgets(cutoff):
    return {m: {risk: Tail.from_stories(h, risk) for risk in RISKS} for m, h in cutoff.items()}


def methods(q, gates, tails):
    n = len(q.length)
    layer = layer_bill(q)
    for name, value, head in (("full", q.final, VOCAB), ("tile", q.small[:, -1], FOUR)):
        yield Outcome(
            Policy(name, "stop", QWEN.layers, 0.0),
            value,
            np.full(n, QWEN.layers, int),
            layer * QWEN.layers + head,
        )
    for m, models in gates.items():
        yield from propose(q, models, tails[m])


def optimistic(q, tail):
    # Even a perfect selector and free head cannot skip these layers at this risk.
    base = np.sort(layer_bill(q))
    k = tail.empty_budget(len(base))
    total = int(base.sum()) * QWEN.layers
    discount = int(base[len(base) - k :].sum()) * (QWEN.layers - min(DEPTHS))
    return k, total - discount


def result(q, r):
    n = len(q.length)
    if r.logits.shape != (n, 4) or not np.isfinite(r.logits).all() or not set(r.stop) <= set(STOPS):
        raise ValueError("Incomplete decision")
    d = r.logits.argmax(1) != q.final.argmax(1)
    count = Counter(map(int, r.stop))
    return dict(
        article=q.number,
        name=r.config.name,
        method=r.config.method,
        kind=r.config.kind,
        level=r.config.level,
        risk=r.config.risk,
        n=n,
        changed=int(d.sum()),
        exits=int((r.stop < QWEN.layers).sum()),
        depth=int(r.stop.sum()),
        ops=int(r.cost.sum()),
        debit=r.debit,
        exposure=r.exposure,
        **{f"at{i}": count[i] for i in STOPS},
    )
