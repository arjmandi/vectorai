"""Fulfil a subset of a binding order in rounds. No reference or unclaimed scores as inputs."""

from dataclasses import dataclass

import numpy as np

from .contest import group, variables
from .inspect_offer import Proposal
from .opportunity import fees, signal
from .opportunity_net import distribution

CONDITIONAL = ("optimal", "one", "stop")
SIMPLE = ("gap", "rate", "prob")
SEQUENTIAL = ("adaptive", "flat", "batch", "independent", "next")


@dataclass(frozen=True)
class Policy:
    method: str
    price: float = 0.0
    bins: int = 16
    partial: float = 0.0
    end: str = "stop"

    @property
    def name(self):
        return f"{self.method}_{self.price:g}_{self.bins}_{self.partial:g}_{self.end}"

    @property
    def teacher(self):
        return self.method in (*CONDITIONAL, "prob") or self.method in SIMPLE and self.end == "stop"


@dataclass
class Forecasts:
    p: np.ndarray | None = None
    centers: np.ndarray | None = None
    reward: object = None

    @classmethod
    def from_inputs(cls, a, t, teacher=None, returns=None):
        p, centers, law = None, None, None
        if teacher is not None:
            net, centers = teacher
            i, j = np.nonzero(t)
            p = np.empty((*t.shape, 16, 3))
            if len(i):
                x = variables(a)[i, j, t[i, j] - 1]
                probs = net.predict_proba(x, thread_count=2)
                rows = np.zeros((len(i), 48))
                rows[:, net.classes_.astype(int)] = probs
                p[i, j] = rows.reshape(-1, 16, 3)
        if returns is not None:
            law = distribution(returns, a, 8)
        return cls(p, centers, law)


@dataclass
class View:
    rows: np.ndarray
    cols: np.ndarray
    width: np.ndarray
    earlier: np.ndarray
    charge: np.ndarray
    margin: np.ndarray
    start: np.ndarray
    end: np.ndarray
    forecast: object = None
    award: object = None

    @classmethod
    def build(cls, a, t, f, rows, cols):
        i, j = np.broadcast_arrays(rows[:, None], cols)
        width = t[i, j]
        w = fees(a["lengths"][rows], a["question"][rows])
        earlier = a["prior"][i, j] + 2.0 * a["head"][i, j, 2]
        return cls(
            rows,
            j,
            width,
            earlier,
            w[np.arange(len(cols))[:, None], j, width - 1],
            a["head"][i, j, 4],
            a["starts"][i, j],
            a["ends"][i, j],
            None if f.p is None else (f.centers, f.p[i, j]),
            None if f.reward is None else Proposal.from_law(f.reward, i, j, width),
        )

    def precompute(self, bins, partial):
        centers, p = self.forecast
        return group(centers, p, self.earlier, bins, partial)


@dataclass
class Result:
    rank: np.ndarray
    width: np.ndarray
    steps: np.ndarray
    value: np.ndarray
    stats: np.ndarray


class Block:
    def __init__(self, a, t, cheap, f):
        n = len(t)
        if (
            t.shape != (n, 8)
            or t.dtype.kind not in "iu"
            or t.min() < 0
            or t.max() > 4
            or cheap.shape != (n,)
        ):
            raise ValueError("Check authorized inspections")
        self.order = t
        self.original = cheap
        self.views = []
        # This is also the immutable tie order for all complete verifier responses.
        order = np.argsort(-(a["prior"] + 2.0 * a["head"][:, :, 2]), axis=1, kind="stable")
        for d in np.unique((t > 0).sum(1)):
            if not d:
                continue
            rows = np.flatnonzero((t > 0).sum(1) == d)
            cols = order[rows, :d]
            if not (t[rows[:, None], cols] > 0).all():
                raise ValueError("Orders must be a prefix of the commissioned passages")
            self.views.append(View.build(a, t, f, rows, cols))
        self.match = {}

    def teacher(self, key, v, i):
        if not key.teacher:
            return None
        name = (key.bins, key.partial, i)
        if name not in self.match:
            self.match[name] = v.precompute(key.bins, key.partial)
        return self.match[name]

    def read(self, cfg, purchase, screen=True):
        """purchase accepts a [question, source] width matrix and returns only purchased replies."""
        if cfg.method not in (*CONDITIONAL, *SIMPLE, *SEQUENTIAL, "full", "prior"):
            raise ValueError("Unknown stopping rule")
        n = len(self.order)
        result = Result(
            self.original.copy(),
            np.zeros(n, "i"),
            np.zeros_like(self.order),
            np.full((n, 2), np.nan),
            np.zeros((n, 3), "i8"),
        )
        # Mutable state is local to this invocation.
        state = [
            (
                v,
                np.arange(len(v.rows)),
                np.full(v.cols.shape, np.nan),
                np.full(v.cols.shape, -1, "i"),
                self.teacher(cfg, v, i),
            )
            for i, v in enumerate(self.views)
        ]
        for r in range(9):
            requested = np.zeros_like(self.order)
            later = []
            for v, left, seen, bins, mass in state:
                which = v.rows[left]
                order = v.cols[left]
                z = seen[left]
                paid = np.isfinite(z)
                fee = v.charge[left] * cfg.price / 128.0
                buy = np.zeros_like(z, dtype=bool)
                terminal = np.where(paid, z, -np.inf).argmax(1)
                upgrade = paid[np.arange(len(z)), terminal]
                if cfg.method == "full" and r == 0:
                    buy[:] = True
                elif cfg.method in CONDITIONAL:
                    act, score, _, _ = mass.take(left).choose(fee, z, cfg.method)
                    if not r:
                        result.value[which] = score
                    terminal = act[:, 0]
                    upgrade = paid[np.arange(len(z)), terminal]
                    check = act[:, 1] >= 0
                    buy[check, act[check, 1]] = True
                elif cfg.method in SIMPLE:
                    if not r:
                        if cfg.method == "prob":
                            buy = 1.0 - mass.marks[left].sum(-1) > fee
                        elif cfg.method == "gap":
                            buy = v.margin[left] < cfg.price
                        else:
                            buy = v.margin[left] * v.charge[left] / 128.0 < cfg.price
                    if cfg.end == "stop":
                        terminal = mass.take(left).choose(fee, z, "stop")[0][:, 0]
                        upgrade = paid[np.arange(len(z)), terminal]
                elif cfg.method in SEQUENTIAL:
                    option = v.award.take(left)
                    know = bins[left]
                    if not r or cfg.method not in ("batch", "independent"):
                        short = cfg.method == "next"
                        a, y, log = option.decide(
                            fee,
                            know,
                            1 if short else 4,
                            "adaptive" if short else cfg.method,
                            screen,
                        )
                        buy = a.astype(bool)
                        result.stats[which] += log
                        if not r:
                            result.value[which] = y[:, [1, 0]]
                    terminal, upgrade = option.choose(know)
                done = ~buy.any(1)
                idx = np.arange(len(left))
                result.rank[which[done]] = order[idx, terminal][done]
                result.width[which[done]] = np.where(upgrade, v.width[left, terminal], 0)[done]
                if not done.all():
                    if (buy & paid).any():
                        raise ValueError("Duplicate purchase")
                    i, j = np.nonzero(buy)
                    req = which[i], order[i, j]
                    requested[req] = v.width[left[i], j]
                    result.steps[req] = r + 1
                    later.append((v, left[~done], seen, bins, mass, left[i], j))
            if not later:
                break
            if r == 8:
                raise ArithmeticError("More rounds than available readings")
            if np.any((requested != 0) & (requested != self.order)):
                raise ArithmeticError("Unauthorized purchase")
            reply = purchase(requested)
            state = []
            for v, left, seen, bins, mass, i, j in later:
                a = reply[v.rows[i], v.cols[i, j]]
                if not np.isfinite(a).all() or np.any(a[:, 1] <= a[:, 0]):
                    raise ValueError("Incomplete response")
                seen[i, j] = v.earlier[i, j] + 1.5 * (a[:, 2].astype("d") - 0.5 * a[:, 3])
                if cfg.method in SEQUENTIAL:
                    bins[i, j] = signal(np.column_stack([v.start[i, j], v.end[i, j]]), a)
                state.append((v, left, seen, bins, mass))
        return result
