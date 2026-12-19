"""Live evaluation after first retrieval, charging every actually scored connection."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import expit

from .origin_box import Envelope, Used, observed, read
from .origin_edges import Batch
from .origin_law import before, event_model, mixed


@dataclass(frozen=True)
class Schedule:
    batch: int = 8
    block: int = 16384
    threads: int = 2
    waves: tuple = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)

    def __post_init__(self):
        if not (
            1 <= self.batch <= 128
            and 1 <= self.threads <= 32
            and self.block > 0
            and self.waves
            and self.waves[0] > 0
            and all(i < j for i, j in zip(self.waves, self.waves[1:], strict=False))
        ):
            raise ValueError("Invalid live schedule")


def batch_predict(trained, data, schedule):
    x = np.asfortranarray(data.reshape(-1, data.shape[-1]))
    return (
        trained.predict(x, prediction_type="RawFormulaVal", thread_count=schedule.threads)
        .astype("f")
        .reshape(data.shape[:-1])
    )


class Observe:
    def __init__(self, kernel, batch, model, schedule):
        self.kernel = kernel
        self.batch = batch
        self.model = model
        self.schedule = schedule
        self.predict = self.design = 0.0
        self.calls = self.billed = 0

    def __call__(self, q, i, j):
        n = len(q)
        self.billed += n
        out = np.empty(n, "f")
        for t in range(0, n, self.schedule.block):
            self.calls += 1
            g = slice(t, t + self.schedule.block)
            start = perf_counter()
            edge = self.batch.design(self.kernel, q[g], i[g], j[g])
            now = perf_counter()
            out[g] = batch_predict(self.model, edge, self.schedule)
            self.design += now - start
            self.predict += perf_counter() - now
        return out


def simple(val, cost, group):
    z = np.zeros(len(val), int)
    return Used(observed(val, cost, group), z, z, z[:, None], z, z, val)


def bulk(x, cost, spec, observe, group, kind):
    env = Envelope(x, spec)
    n, m = env.a.shape
    d = spec.depth
    eligible = np.arange(m)[None, :] > np.arange(d)[:, None]
    length = np.full(n, d)
    if kind == "mass":
        reached = env.prefix[:, 1:] >= 0.95
        length = np.where(reached.any(1), reached.argmax(1) + 1, d)
    elif kind not in ("bulk", "rectangle"):
        raise ValueError("Unknown bulk option")
    active = np.arange(d)[None, :, None] < length[:, None, None]
    q, i, j = np.nonzero(active & (eligible | (kind == "rectangle"))[None, :, :])
    response = observe(q, i, j)
    counts = np.bincount(q, minlength=n)
    if kind == "rectangle":
        take = j > i
        q, i, j, response = q[take], i[take], j[take], response[take]
    changes = env.change(response, q, i, j)
    v = env.start + np.bincount(q * m + j, changes, minlength=n * m).reshape(n, m)
    mid = env.estimate(v)
    return Used(
        observed(mid, cost, group),
        counts,
        np.ones(n, int),
        np.zeros((n, 1), int),
        np.minimum(length, m - 1 if kind != "rectangle" else m),
        counts,
        mid,
    )


def execute(book, models, kernel, loc, spec, kind, schedule, group="all"):
    """Read source observations. No saved conditional forecasts or labels are accepted."""
    start = perf_counter()
    before_calls = 0
    before_cost = 0
    obs = None
    if spec.model == "prior":
        ids = book.rank[loc]
        used = simple(book.logits[loc], book.words[ids], group)
    else:
        batch = Batch([book.sample(u, 512) for u in loc])
        ids = batch.ids
        x = dict(prior=batch.prior)
        need = set([spec.model] if spec.simple else ["later"])
        if not spec.simple and spec.law in ("hazard", "independent"):
            need.add(spec.law)
        for k in sorted(need):
            x[k] = batch_predict(models[k], batch.x, schedule).astype("d")
            before_calls += 1
        before_cost = perf_counter() - start
        if spec.simple:
            used = simple(x[spec.model], batch.cost, group)
        elif not spec.depth:
            a = event_model(x, spec.law)
            value = mixed(a + before(a) * expit(x["later"]), batch.prior, spec.alpha)
            used = simple(value, batch.cost, group)
        else:
            if spec.model != "link":
                raise ValueError("Only linked conditionals implemented live")
            obs = Observe(kernel, batch, models["link"], schedule)
            if kind in ("bulk", "rectangle", "mass"):
                used = bulk(x, batch.cost, spec, obs, group, kind)
            else:
                used = read(x, batch.cost, spec, obs, group, kind, schedule.waves)
    writing = perf_counter()
    text = render(book.x["docs"], ids, used.show)
    done = perf_counter()
    charges = dict(
        total=done - start,
        base=before_cost,
        base_calls=before_calls,
        design=0.0 if obs is None else obs.design,
        predict=0.0 if obs is None else obs.predict,
        calls=0 if obs is None else obs.calls,
        output=done - writing,
        bytes=len(text),
        pairs=used.paid.sum(),
        starts=used.started.sum(),
        waves=used.waves.sum(),
        peak=used.peak.sum(),
        max_waves=used.waves.max(),
    )
    if (0 if obs is None else obs.billed) != int(charges["pairs"]):
        raise ArithmeticError("Uncharged comparisons")
    return charges, used, text


def render(docs, ids, show):
    # Source order is a part of the output contract at every budget.
    return "\n\n\n".join(
        "\n\n".join(docs[i] for i in np.sort(r[idx]))
        for r, levels in zip(ids, show, strict=True)
        for idx in levels
    ).encode("utf-8")
