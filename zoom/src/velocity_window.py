"""Service arithmetic and a proof check from independent recordings. No device required."""

from dataclasses import dataclass

import numpy as np

from .velocity_apply import FOUR, QWEN, VOCAB, head_charge, layer_bill
from .velocity_fit import DEPTHS, PLANS, RISKS, Offers, offers
from .velocity_law import margin
from .velocity_order import charges, verify
from .velocity_risk import Account, Tail, stream


@dataclass(frozen=True)
class Mode:
    name: str
    method: str
    kind: str
    risk: float

    def __post_init__(self):
        if (
            not self.name
            or self.method not in PLANS
            or self.risk not in RISKS
            or self.kind not in ("any", "first", "prefix")
        ):
            raise ValueError("Check serving mode")


LIVE = (
    Mode("v_change", "change", "any", 0.01),
    Mode("v_raw", "raw", "any", 0.01),
    Mode("v_order", "change", "prefix", 0.01),
    Mode("v_relax", "change", "prefix", 0.05),
)


def vector(gate, pair, seen):
    """Use one row with the same strides and reductions in calibration and deployment."""
    if len(pair) != 2 or pair[0].ndim != 1 or pair[1].shape != pair[0].shape:
        raise ValueError("Expected two available state vectors")
    if seen.shape != (gate.stop, 4):
        raise ValueError("Only the present and past outputs can be used")
    observed = np.ascontiguousarray(seen, dtype=np.float32)[None]
    x = tuple(np.ascontiguousarray(a, dtype=np.float16)[None] for a in pair)
    prediction = gate.score(x, observed)[0]
    return prediction, float(margin(prediction) / gate.scale)


def individual(q, gates):
    if tuple(g.stop for g in gates) != DEPTHS or len({g.method for g in gates}) != 1:
        raise ValueError("Wrong offer sequence")
    n = len(q.length)
    z = np.empty((n, len(DEPTHS), 4))
    c = np.empty(z.shape[:2])
    for j, g in enumerate(gates):
        (h, v), t = q.inputs(g.stop)
        for i in range(n):
            z[i, j], c[i, j] = vector(g, (h[i], v[i]), t[i])
    return Offers(z, c, z.argmax(2))


def key(method, kind, risk):
    return f"{method}_{kind}_{round(100 * risk)}"


def calibrate(group, models, reference):
    """Transport check between calibration host, one-row service and stored batched events."""
    if [q.number for q in group] != list(range(59, 118)):
        raise ValueError("Use the designated calibration set only")
    output, audit = {}, []
    output["sizes"] = np.asarray([len(q.length) for q in group], np.int64)
    for method, gates in models.items():
        stored = {key(method, k, a): [] for k in ("any", "first", "prefix") for a in RISKS}
        for idx, q in enumerate(group):
            row = individual(q, gates)
            batch = offers(q, gates)
            old = reference[method][idx]
            truth = q.final.argmax(1)
            for risk, different in charges(row.scores, row.selected, truth, RISKS, len(group)):
                for kind, values in different.items():
                    stored[key(method, kind, risk)].append(values)
                valid = np.isfinite(old)
                current = different["any"]
                common = valid & np.isfinite(current)
                diff = np.abs(old[common] - current[common])
                audit.append(
                    dict(
                        method=method,
                        article=q.number,
                        risk=risk,
                        n=len(q.length),
                        logits=float(np.max(np.abs(row.logits - batch.logits))),
                        scores=float(np.max(np.abs(row.scores - batch.scores))),
                        letters=int((row.selected != batch.selected).sum()),
                        max_wrong=float(diff.max(initial=0.0)),
                        coverage=int(np.sum(valid != np.isfinite(current))),
                        **{k: int(np.isfinite(v).sum()) for k, v in different.items()},
                    )
                )
        output.update({k: np.concatenate(v) for k, v in stored.items()})
    return output, audit


def rebuild(data, spec):
    sizes = data["sizes"]
    values = data[key(spec.method, spec.kind, spec.risk)]
    if (
        sizes.shape != (59,)
        or sizes.dtype.kind not in "iu"
        or sizes.min() < 1
        or values.shape != (sum(sizes),)
    ):
        raise ValueError("Incomplete threshold inventory")
    groups = np.split(values, np.cumsum(sizes)[:-1])
    return Tail.from_stories(groups, spec.risk)


class Service:
    """One account for a whole, known-size story, including both authors' requests."""

    def __init__(self, spec, gates, tail, n):
        if tuple(g.stop for g in gates) != DEPTHS or any(g.method != spec.method for g in gates):
            raise ValueError("Invalid live model")
        self.spec = spec
        self.gates = {g.stop: g for g in gates}
        self.account = Account(tail, n, tail.empty_budget(n) // 2)
        self.index = 0

    def possible(self):
        if self.index >= self.account.size:
            raise IndexError("Story is complete")
        if not self.account.used:
            return self.account.tail.empty_budget(self.account.size) > 0
        allowed = self.account.tail.available(self.account.size, self.account.low)
        return len(self.account.used) < allowed

    def offer(self, score):
        return self.account.offer(self.index, score)

    def advance(self, depth):
        if self.index >= self.account.size or depth not in (*DEPTHS, QWEN.layers):
            raise ValueError("Invalid order or stopping depth")
        if (depth < QWEN.layers) != (self.index in self.account.used):
            raise ArithmeticError("Exit recorded incorrectly")
        self.index += 1

    def check(self):
        if self.index != self.account.size:
            raise ArithmeticError("Story ended prematurely")
        a = self.account
        if not a.used:
            return 0.0
        if len(a.used) > a.tail.available(a.size, a.low):
            raise ArithmeticError("Overdrawn service")
        return (a.tail.charge(a.low) / a.tail.scale + len(a.used) / a.size) / (a.tail.count + 1)


def stage_bill(gates, stop, attempts):
    if stop == QWEN.layers:
        if attempts not in (0, len(DEPTHS)):
            raise ValueError("Unexpected fallback")
    elif stop not in DEPTHS or attempts != 1 + DEPTHS.index(stop):
        raise ValueError("A required offer was skipped")
    if gates[0].method not in ("change", "raw"):
        raise ValueError("Only the live methods have a timed account")
    return sum(head_charge(g) for g in gates[:attempts]) + (VOCAB if stop == QWEN.layers else 0)


def replay(q, spec, gates, tail):
    """Compute every offer independently, then check in-order affordability and cost."""
    row = individual(q, gates)
    result = stream(tail, row.scores, 0.5)
    verify(row.scores, result)
    live = Service(spec, gates, tail, len(q.length))
    report = []
    cost = layer_bill(q)
    for i, t in enumerate(result):
        offers_here = []
        z = q.final[i].astype(float)
        stop = QWEN.layers
        if live.possible():
            for j, depth in enumerate(DEPTHS):
                score = float(row.scores[i, j])
                offers_here.append(score)
                if live.offer(score):
                    z = row.logits[i, j]
                    stop = depth
                    break
        if stop != (*DEPTHS, QWEN.layers)[t]:
            raise ArithmeticError("Shortcut changed the stop")
        live.advance(stop)
        report.append(
            dict(
                stop=stop,
                scores=offers_here,
                logits=z.tolist(),
                mac=int(cost[i]) * stop + stage_bill(gates, stop, len(offers_here)),
            )
        )
    return report, live.check()


def compare_row(record, expected):
    if record["stop"] != expected["stop"] or len(record["scores"]) != len(expected["scores"]):
        raise ArithmeticError("Stop or number of offers changed")
    x, y = (np.array(r["logits"], float) for r in (record, expected))
    if x.shape != (4,) or y.shape != (4,) or not np.isfinite([x, y]).all():
        raise ValueError("Missing or invalid predictions")
    s, t = (np.array(r["scores"], float) for r in (record, expected))
    if not np.isfinite([s, t]).all():
        raise ValueError("Nonfinite confidence")
    return (
        int(np.argmax(x) != np.argmax(y)),
        float(np.abs(x - y).max()),
        float(np.abs(s - t).max(initial=0.0)),
    )


def tile_cost(q):
    return layer_bill(q) * QWEN.layers + FOUR
