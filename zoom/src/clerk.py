"""Routing and display of newly computed observations with at most two complete readers."""

from dataclasses import dataclass

import numpy as np

from . import census, membership
from .enumeration import DIR, Request
from .enumeration_addresses import Surface
from .graft import bids, costs, pair, purchase, variables
from .membership import endpoints, vocabulary
from .pupil_data import STAGES
from .pupil_law import MODES
from .revision_area import LEVELS as EARLY
from .revision_inputs import Design, entry
from .tally_choice import LEVELS
from .tally_data import STAGES as DEEP

HOME = DIR / "clerk"
SEED = 184672
PASSES = (1, 2, 3)


@dataclass(frozen=True)
class Procedure:
    family: str
    depth: int = 12
    budget: int = 0

    @property
    def adaptive(self):
        return self.budget > 0

    @property
    def both(self):
        return self.adaptive or self.family == "fused"

    @property
    def old(self):
        return self.both or self.family == "small"

    @property
    def teacher(self):
        return self.both or self.family == "teacher"

    @property
    def key(self):
        if self.adaptive:
            return self.family + str(self.budget)
        return self.family if self.family in ("small", "fused") else self.family + str(self.depth)


def methods():
    modes = [Procedure("teacher", k) for k in (8, 12)]
    modes += [Procedure("small")]
    modes += [Procedure(m, k) for m in MODES for k in STAGES]
    modes += [Procedure("discount", budget=f) for f in (350, 500, 625, 750)]
    modes += [Procedure("signed", budget=500), Procedure("fused")]
    return {m.key: m for m in modes}


def sequence():
    rng = np.random.default_rng(SEED)
    for k in PASSES:
        for index, name in enumerate(rng.permutation(list(methods())).tolist(), 1):
            yield k, index, name


def line(item, d):
    sizes = tuple(map(len, item.pieces))
    return costs(sizes, d), sum(sizes), len(sizes)


def bill(small, large):
    if not small or len(small) != len(large):
        raise ValueError("Both input costs are required")
    x = np.asarray([line(a, 384) for a in small], np.int64)
    y = np.asarray([line(a, 768) for a in large], np.int64)
    return np.column_stack((x[:, 0], y[:, 0], x[:, 1], y[:, 1], x[:, 2], y[:, 2]))


def select(rows, charge, alpha, estimators, procedure):
    if not procedure.both:
        raise ValueError("One encoder")
    if not procedure.adaptive:
        return np.ones(len(rows), bool)
    x = variables(rows, charge)
    pred = np.zeros((len(rows), 4))
    indices = (2,) if procedure.family == "signed" else (0, 1)
    for i, net in zip(indices, estimators, strict=True):
        pred[:, i] = net.predict(x, thread_count=1)
    if procedure.family == "signed":
        price = pred[:, 2]
    else:
        price = (1 - alpha) * pred[:, 0].clip(min=0) - alpha * pred[:, 1].clip(min=0)
    return purchase(charge, np.arange(len(rows)), price, 512, procedure.budget).selected


def verify_order(rows, charge, alpha, estimators, procedure, mask):
    if not procedure.adaptive:
        if not mask.all():
            raise ArithmeticError("Missing complete observation")
        return
    x = variables(rows, charge)
    pred = np.zeros((len(rows), 4))
    ix = (2,) if procedure.family == "signed" else (0, 1)
    for k, model in zip(ix, estimators, strict=True):
        pred[:, k] = model.predict(x, thread_count=1)
    order = bids(rows, pred, alpha)[procedure.family]
    available = int(charge[:, 1].sum()) * procedure.budget // 1000 - int(charge[:, 0].sum())
    group = set()
    for i in sorted(range(len(rows)), key=lambda i: -order[i] / charge[i, 1]):
        if order[i] > 0 and charge[i, 1] <= available:
            group.add(i)
            available -= int(charge[i, 1])
    if set(np.flatnonzero(mask)) != group or available < 0:
        raise ArithmeticError("Live allocation differs")


def short(x, tok):
    return entry(x, [tok[0]])


def old_show(x, observation):
    """Discard only names that cannot enter the least expensive display."""
    panel = membership.solve(endpoints(observation[0], 0.75, 0), vocabulary(x.words), 0.20, 1.0)
    plan = panel.plan()
    surface = Surface.from_request(x)
    return tuple(tuple(sorted(surface.convert(panel.spans[plan.choose(t)]))) for _, t in EARLY)


def refined(x, observation, d):
    scores, h = observation
    table = census.solve(
        endpoints(scores, d.temperature, d.fee), vocabulary(x.words), round(d.price - 0.125, 3)
    )
    prior = table.mixture(h, d.trust, d.head, d.null)
    shown = d.read(x, table, prior)
    surface = Surface.from_request(x)
    return tuple(surface.convert(shown[k]) for k in LEVELS)


def raw(observation, d):
    a, b = observation
    j = DEEP.index(d.depth)
    return ((None,) * j + (a,), (None,) * j + (b,))


def combine(xs, rows, selected, observations, d, classes):
    ids = np.flatnonzero(selected)
    if len(ids) != len(observations):
        raise ArithmeticError("Missing paid observations")
    result = [row.menu for row in rows]
    if len(ids):
        late = [
            pair(xs[j], rows[j], d, raw(obs, d)) for j, obs in zip(ids, observations, strict=True)
        ]
        design = Design.from_rows(late)
        fields = (design.empty, design.examples)
        p = [
            net.predict_proba(z, thread_count=1)[:, 1] if len(z) else np.empty(0)
            for net, z in zip(classes, fields, strict=True)
        ]
        assigned = design.assign(*p, np.ones(len(ids), bool))
        for j, i in enumerate(ids):
            result[i] = assigned[j]
    return [tuple(m.spans(t) for _, t in EARLY) for m in result]


def validate(x, spans):
    if not isinstance(x, Request) or len(spans) != 3:
        raise ValueError("Expected three views")
    text = Surface.from_request(x)
    if not set(spans[0]) <= set(spans[1]) <= set(spans[2]):
        raise ArithmeticError("Lost a quotation")
    names = text.names(spans[2])
    if len(names) != len(spans[2]):
        raise ArithmeticError("Ambiguous name or address")
    return sum(map(len, spans))
