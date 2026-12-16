"""Causal threshold policy and work accounting for an existing set of complete trajectories."""

from dataclasses import dataclass

import numpy as np

from .sentry_flow import expected, offers, replay
from .sentry_value import choose, field, learn


@dataclass(frozen=True)
class Path:
    score: np.ndarray
    decisions: np.ndarray
    costs: np.ndarray

    def __post_init__(self):
        n, d = self.score.shape
        if (
            min(n, d) < 1
            or self.decisions.shape != (n, d + 1)
            or self.costs.shape != (n, d + 1)
            or not np.isfinite(self.score).all()
            or self.decisions.dtype.kind not in "iu"
            or self.costs.dtype.kind != "i"
            or self.costs.min() < 0
            or np.any(np.diff(self.costs, axis=1) < 0)
        ):
            raise ValueError("Check path")

    @property
    def bad(self):
        return self.decisions[:, :-1] != self.decisions[:, [-1]]

    @property
    def savings(self):
        return self.costs[:, [-1]] - self.costs[:, :-1]

    def depths(self):
        n, d = self.score.shape
        return Path(np.broadcast_to(np.arange(d), (n, d)), self.decisions, self.costs)


def train(sources):
    return learn(
        *(np.vstack([getattr(s, key) for s in sources]) for key in ("score", "bad", "savings"))
    )


def plans(curve, n, finer):
    main, all_dynamic, all_fixed = choose(curve, n)
    alt = main["dynamic"]
    if finer:
        for i in (2, 8):
            main["sub" + str(i)] = field(curve, alt.law, n, parts=i)
        for i in (16, 128):
            main["block" + str(i)] = field(curve, alt.law, n, width=i)
        if any(v.value > alt.value + 1e-6 for v in main.values()):
            raise ArithmeticError("Discrete forecast below a restricted plan")
    settings = []
    for a, b in zip(all_dynamic, all_fixed, strict=True):
        law = a.law
        if law != b.law or b.value > a.value + 1e-6:
            raise ArithmeticError("Check optimization")
        settings.append(
            dict(
                stages=law.stages,
                growth=law.base,
                denominator=law.denominator,
                first=law.rates[0],
                last=law.rates[-1],
                bound=float(law.failure),
                mean_bound=float(law.expected_limit),
                dynamic=a.value,
                fixed=b.value,
                chosen=int(law == alt.law),
                chosen_fixed=int(law == main["fixed"].law),
            )
        )
    return main, settings


def expectation(weights, columns):
    return {k: float((v * weights).sum()) for k, v in columns.items()}


def evaluate(path, options, seed, columns):
    """Report exact expectations and one preassigned realization including its audits."""
    n, d = path.score.shape
    if any(y.shape != (n, d + 1) or not np.isfinite(y).all() for y in columns.values()):
        raise ValueError("Incomplete outcome")
    core = {"work": path.costs, "wrong": path.decisions != path.decisions[:, [-1]], **columns}
    main = offers(path.score, options["dynamic"].cuts)
    for name, p in options.items():
        law = p.law
        law.verify()
        flow = expected(path.score, path.bad, p)
        actual = replay(path.score, path.decisions, p, seed)
        picks = flow.proposed
        if not np.array_equal(actual.offered, picks[np.arange(n), actual.stage]):
            raise ArithmeticError("Delayed offer differs from the offline replay")
        measure = expectation(flow.released, core)
        fixed = {k: float(v[np.arange(n), actual.completed].sum()) for k, v in core.items()}
        same = law == options["dynamic"].law
        offer = (flow.stage * (picks < d)).sum()
        if abs(offer - flow.audited.sum() - flow.released[:, :-1].sum()) > 1e-7:
            raise ArithmeticError("Check offers")
        mismatch = (picks != main) if same else None
        row = dict(
            policy=name,
            n=n,
            stages=law.stages,
            base=law.base,
            first=law.probs[0],
            last=law.probs[-1],
            cap=law.allow,
            bound=float(law.failure),
            failure=flow.failure,
            expected_limit=float(law.expected_limit),
            forecast=p.value,
            objective=p.objective,
            candidates=offer,
            audits=flow.audited.sum(),
            caught=flow.caught.sum(),
            early=flow.released[:, :-1].sum(),
            exhaust=flow.end[-1],
            cutoff_changes=int((p.cuts[1:] != p.cuts[:-1]).sum()),
            triggers=int(mismatch.sum()) if same else "",
            trigger_mass=float((flow.stage * mismatch).sum()) if same else "",
            realized_wrong_over_cap=int(fixed["wrong"] > law.allow),
            realized_audits=actual.audits,
            realized_caught=actual.catches,
            realized_early=actual.saved,
            **measure,
            **{"realized_" + k: v for k, v in fixed.items()},
        )
        yield row, actual
