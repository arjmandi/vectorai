"""Instrument the original service only inside one synchronous call at a time."""

from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from . import fast_quote, gather, queue_live
from .gather_model import Models as Rich
from .queue_budget import SEED, Answer, strength
from .queue_swap import check, cosine, recipe, select
from .rescue_model import Models as Weak


class GapPolicy:
    def __init__(self, mode):
        self.mode = mode
        self.v = []
        self.details = {}

    def collect(self, base):
        def retrieve(requests, use):
            check(not use)
            q, ids, score = base(requests, use)
            self.v.append(cosine(q.pooled, reader.dense[ids]))
            return q, ids, score

        reader = base.__self__
        return retrieve

    def __call__(self, prior, store):
        check(not self.details)
        score = np.concatenate(self.v) if self.mode == "adaptive_cosine" else prior
        i, j, count = select(score)
        raw = store.buy(i, j)
        marks = np.full(prior.shape, -np.inf)
        marks[i, j] = prior[i, j].astype(float) + 1.5 * strength(raw)
        pick = marks.argmax(1)
        check(np.all(np.isfinite(marks[np.arange(len(pick)), pick])))
        self.details = dict(gap_score=score, gap_prior=prior, gap_count=count)
        return Answer(store.charged(), (2 * pick + 1).astype("B"))


class Diagnostic:
    def __init__(self, plan):
        self.plan = plan
        self.calls = 0
        self.requests = 0
        self.original = gather.Tokens.analyze

    def path(self, mass, edge, signal, solver):
        self.calls += len(signal)
        check(self.plan.proposal in ("exchange_zero", "exchange_step"))
        if self.plan.proposal == "exchange_zero":
            return signal
        return fast_quote.update(mass, edge, signal)

    def substitute(self):
        def analyze(bank, y, ids, view, block=96):
            check(view == "field" and self.plan.spatial in ("single", "box"))
            self.requests += len(ids)
            z = self.original(bank, y, ids, self.plan.spatial, block)
            if self.plan.spatial == "single":
                check(self.plan.service in ("independent", "one") and self.plan.trained)
                return z
            # The frozen downstream proposal calibration expects the last 21 columns.
            # Preserve dimensions and also keep the originals for the box-specific heads.
            check(gather.SIZE == 75 and gather.JOINT == 21)
            z[:, :, -21:] = z[:, :, -42:-21]
            return z

        return analyze


@dataclass
class Assets:
    classifiers: dict
    step: object

    @classmethod
    def load(cls, solver):
        return cls(
            {"rich_box": Rich("box"), "rich_single": Rich("single"), "weak": Weak("single")},
            fast_quote.Model("step", solver, mx.float32),
        )


def serve(name, job, indices, rest, earlier, extra, requests):
    plan = recipe(name)
    reader, secondary = indices[plan.category]
    models = rest.copy()
    diag = Diagnostic(plan)
    gap = GapPolicy(plan.external)
    if plan.trained:
        models["rich"] = extra.classifiers["rich_" + plan.spatial]
        models["weak"] = extra.classifiers["weak"]
    if plan.proposal == "step":
        models["exchange"] = models["equilibrium"] = extra.step

    # These are process-local replacements. No other thread serves requests.
    with ExitStack() as context:
        if plan.spatial != "field":
            context.enter_context(patch.object(gather.Tokens, "analyze", diag.substitute()))
        if plan.proposal in ("exchange_zero", "exchange_step"):
            context.enter_context(patch.object(fast_quote, "path", diag.path))
        if plan.external:
            if plan.external == "adaptive_cosine":
                context.enter_context(
                    patch.object(reader, "retrieve", gap.collect(reader.retrieve))
                )
            context.enter_context(patch.object(queue_live, "exhaustive", gap))
        if plan.service == "earlier":
            out = queue_live.previous(earlier, requests)
        else:
            seed = SEED + (0 if job == "pilot" else int(job[-1]))
            out = queue_live.timed(plan.service, reader, secondary, models, requests, seed)
        check(diag.requests == (len(requests) if plan.spatial != "field" else 0))
        check(
            diag.calls
            == (len(requests) if plan.proposal in ("exchange_step", "exchange_zero") else 0)
        )
        if plan.external:
            check(len(gap.details["gap_count"]) == len(requests))
            out.details.update(gap.details)
    return out, diag.requests, diag.calls
