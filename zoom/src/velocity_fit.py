"""Training, tuning and protected calibration of the four-way trajectory forecasts."""

from dataclasses import dataclass

import numpy as np

from .velocity_law import Fit, Probe, centered, fold, margin
from .velocity_risk import errors

DEPTHS = (12, 16, 20, 24, 28, 30, 32, 34)
GAP = 4
PLANS = {
    "raw": ("raw", False),
    "history": ("logits", True),
    "state": ("state", False),
    "state_shift": ("state", True),
    "pair": ("pair", True),
    "change": ("change", True),
    "change_direct": ("change", False),
}
GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
RISKS = (0.01, 0.02, 0.05, 0.1)


@dataclass(frozen=True)
class Path:
    number: int
    prefix: int
    length: np.ndarray
    state: np.ndarray
    small: np.ndarray
    final: np.ndarray

    def __post_init__(self):
        n = len(self.length)
        if (
            n < 1
            or self.prefix < 1
            or self.length.shape != (n,)
            or self.length.dtype.kind not in "iu"
            or self.length.min() < 1
            or self.state.ndim != 3
            or self.state.shape[:2] != (n, 36)
            or self.state.shape[-1] < 1
            or self.small.shape != (n, 36, 4)
            or self.final.shape != (n, 4)
            or not all(np.isfinite(v).all() for v in (self.state, self.small, self.final))
        ):
            raise ValueError("Check trajectory data")

    def inputs(self, stop):
        if stop not in DEPTHS:
            raise ValueError("Unsupported offer")
        return (self.state[:, stop - 1], self.state[:, stop - GAP - 1]), self.small[:, :stop]

    def targets(self):
        return np.concatenate((self.small[:, :-1], self.final[:, None]), axis=1)


def collect(items, stop):
    entries = [s.inputs(stop) for s in items]
    states = tuple(np.concatenate([h[i] for h, _ in entries]) for i in (0, 1))
    return states, np.concatenate([p for _, p in entries])


@dataclass(frozen=True)
class Gate:
    method: str
    stop: int
    penalty: float
    scale: float
    model: Probe | None

    def __post_init__(self):
        if (
            self.method not in PLANS
            or self.stop not in DEPTHS
            or not 0.001 <= self.scale < np.inf
            or (self.model is None) != (self.method == "raw")
        ):
            raise ValueError("Check gate")
        if self.model is not None:
            design, shift = PLANS[self.method]
            if (
                self.model.design != ("pair" if design == "change" else design)
                or self.model.shift != shift
                or self.penalty not in GRID
            ):
                raise ValueError("Incorrect readout")

    def score(self, states, seen):
        if seen.shape[1] != self.stop:
            raise ValueError("Only the observed prefix can be used")
        if self.model is None:
            return centered(seen[:, -1])
        return self.model.predict(states, seen)

    @property
    def elements(self):
        # The scale and, where used, affine coefficients. Model logits need no new weights.
        return 1 + (0 if self.model is None else self.model.elements)


def compare(z, y):
    correct = (z.argmax(1) == y.argmax(1)).sum()
    return dict(
        n=len(z),
        same=int(correct),
        squared=float(np.square(z - centered(y)).sum()),
        margin=float(margin(z).sum()),
    )


def calibrate_depth(fit, dev, stop):
    x, r = collect(fit, stop)
    u, c = collect(dev, stop)
    full = np.concatenate([q.targets() for q in fit])
    y = np.concatenate([q.final for q in dev])
    rows = []
    answer = {}
    for method, (design, shift) in PLANS.items():
        least = None if design == "raw" else Fit.prepare(x, r, design)
        grid = (0.0,) if least is None else GRID
        best = None
        for penalty in grid:
            model = None if least is None else least.train(full, penalty, shift)
            z = centered(c[:, -1]) if model is None else model.predict(u, c)
            metric = compare(z, y)
            rmse = np.sqrt(metric["squared"] / (4 * len(y)))
            row = dict(
                method=method,
                stop=stop,
                penalty=penalty,
                **metric,
                rmse=float(rmse),
                selected=0,
                path_gap="",
                compiled_gap="",
            )
            rows.append(row)
            criterion = (rmse, -penalty)
            if best is None or criterion < best[0]:
                best = criterion, row, model, z
        _, row, model, z = best
        row["selected"] = 1
        if method == "change":
            explicit = least.train(full, row["penalty"], True, True)
            row["path_gap"] = float(np.abs(explicit.predict(u, c) - z).max())
            if row["path_gap"] > 2e-7:
                raise ArithmeticError("Disagreement on terminal forecast")
        if model is not None:
            model = fold(model)
        gate = Gate(method, stop, row["penalty"], max(0.001, row["rmse"]), model)
        row["compiled_gap"] = float(np.abs(gate.score(u, c) - z).max())
        if row["compiled_gap"] > 2e-7:
            raise ArithmeticError("Compiled forecast differs")
        answer[method] = gate
    return answer, rows


def fit_gates(train, tuning):
    if (
        len(train) != 48
        or len(tuning) != 11
        or [x.number for x in [*train, *tuning]] != list(range(59))
    ):
        raise ValueError("Separate fitting and tuning cohorts are required")
    gates = {m: [] for m in PLANS}
    results = []
    for stop in DEPTHS:
        group, rows = calibrate_depth(train, tuning, stop)
        for k, g in group.items():
            gates[k].append(g)
        results += rows
    return gates, results


@dataclass(frozen=True)
class Offers:
    logits: np.ndarray
    scores: np.ndarray
    selected: np.ndarray


def offers(q, models):
    if tuple(g.stop for g in models) != DEPTHS or len({g.method for g in models}) != 1:
        raise ValueError("Check gate sequence")
    z = np.stack([m.score(*q.inputs(m.stop)) for m in models], 1)
    confidence = margin(z) / np.array([g.scale for g in models])[None]
    return Offers(z, confidence, z.argmax(2))


def risks(calibration, gates):
    if [q.number for q in calibration] != list(range(59, 118)):
        raise ValueError("Use only the 59 calibration stories")
    if set(gates) != set(PLANS):
        raise ValueError("Complete all the tuning choices before calibration")
    cutoff = {k: [] for k in gates}
    for q in calibration:
        truth = q.final.argmax(1)
        for k, methods in gates.items():
            seq = offers(q, methods)
            cutoff[k].append(errors(seq.scores, seq.selected, truth))
    return cutoff


def packed(gates, events):
    data = {}
    for method in PLANS:
        if len(events[method]) != 59:
            raise ValueError("Check calibration size")
        data[method + "_events"] = np.concatenate(events[method])
        data[method + "_size"] = np.array(list(map(len, events[method])), np.int32)
        for g in gates[method]:
            key = f"{method}_{g.stop}_"
            data[key + "meta"] = np.array([g.scale, g.penalty])
            if g.model is not None:
                data[key + "bias"] = g.model.intercept
                for i, w in enumerate(g.model.weight):
                    data[key + str(i)] = w
    return data


def unpacked(data):
    gates = {}
    events = {}
    for method, (design, shift) in PLANS.items():
        sizes = data[method + "_size"]
        z = data[method + "_events"]
        if (
            len(sizes) != 59
            or sizes.min() < 1
            or sizes.sum() != len(z)
            or np.any(np.isnan(z))
            or np.any(z == np.inf)
        ):
            raise ValueError("Invalid calibration record")
        events[method] = np.split(z, np.cumsum(sizes)[:-1])
        gates[method] = []
        mode = "pair" if design == "change" else design
        for stop in DEPTHS:
            key = f"{method}_{stop}_"
            scale, penalty = data[key + "meta"]
            model = None
            if mode != "raw":
                w = tuple(data[key + str(i)] for i in range(2 if mode == "pair" else 1))
                model = Probe(mode, shift, w, data[key + "bias"])
            gates[method].append(Gate(method, stop, float(penalty), float(scale), model))
    return gates, events
