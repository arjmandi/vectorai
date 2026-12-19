"""Select one nested reader and fixed fair comparisons before seeing evaluation references."""

from dataclasses import asdict, dataclass, replace
from itertools import product

import numpy as np

from .hickory_loss import LOSSES, ROUNDS
from .orchid import ensure
from .orchid_model import NO_SLOPE, ORDER, PHYSICAL

PREFERENCES = (
    (1.0, 1.0, 1.0),
    (0.8, 1.0, 1.0),
    (1.6, 1.0, 1.0),
    (2.4, 1.0, 1.0),
    (1.45, 1.15, 1.55),
)
COMBINE = (("", 0.0), *((k, m) for k, m in product(("direct", "projection"), (0.25, 0.5, 0.75))))


@dataclass(frozen=True)
class Option:
    kind: str
    loss: str
    rounds: int
    extra: str
    fraction: float
    weight: int
    free: bool

    @property
    def source(self):
        return self.kind, self.loss, self.rounds

    def dict(self):
        return asdict(self)


def grid():
    for k, obj, n, (base, a), u in product(
        ORDER, LOSSES, ROUNDS, COMBINE, range(len(PREFERENCES) + 1)
    ):
        free = u == len(PREFERENCES)
        yield Option(k, obj, n, base, a, 0 if free else u, free)


ALL = tuple(grid())


def chosen(scores):
    """Fixed feature grid. Resolve exact ties by the published enumeration."""
    v = np.asarray(scores, dtype=float)
    ensure(
        v.shape == (len(ALL), 3)
        and np.isfinite(v).all()
        and (v >= 0).all()
        and (v <= 1.00001).all()
    )
    base = v[[t.kind in NO_SLOPE for t in ALL]].max(0)
    worst = (v - base).min(1)
    mean = v.mean(1)

    def pick(group, free, loss=None, average=False):
        ids = [
            i
            for i, t in enumerate(ALL)
            if t.kind in group and t.free == free and (loss is None or t.loss == loss)
        ]
        return ALL[max(ids, key=lambda i: (mean[i], -i) if average else (worst[i], mean[i], -i))]

    best = pick(PHYSICAL, False)
    result = {
        "selected": best,
        "leader": pick(NO_SLOPE, False),
        "new_mean": pick(PHYSICAL, False, average=True),
        "old_mean": pick(NO_SLOPE, False, average=True),
    }
    for k in ORDER:
        for free in (False, True):
            suffix = "_free" if free else ""
            result[k + suffix] = pick((k,), free)
            result[k + "_mean" + suffix] = pick((k,), free, average=True)
            result[k + "_match" + suffix] = replace(
                best, kind=k, free=free, weight=0 if free else best.weight
            )
            for loss in LOSSES:
                result[k + "_" + loss + suffix] = pick((k,), free, loss)
    result["selected_free"] = replace(best, free=True, weight=0)
    ensure(len(result) == 77 and set(result.values()) <= set(ALL))
    ensure(all(k.endswith("_free") == t.free for k, t in result.items()))
    return result


def paths(graph, bank, options):
    """Compute a whole menu. Condition on the middle excerpt and choose its best two neighbors."""
    n = len(options)
    weights = np.array([PREFERENCES[t.weight] for t in options])
    separate = np.array([t.free for t in options])
    fraction = np.array([t.fraction for t in options])[:, None]
    x = []
    for i, size in enumerate(graph.size):
        initial = np.stack([bank[t.source][i] for t in options])
        rival = np.stack([bank[t.extra or t.source][i] for t in options])
        value = ((1 - fraction) * initial + fraction * rival) * weights[:, i, None]
        ensure(value.shape == (n, size) and np.isfinite(value).all())
        x.append(value)
    out = np.column_stack([v.argmax(1) for v in x])
    for first in range(0, n, 160):
        ind = np.flatnonzero(~separate[first : first + 160]) + first
        if not len(ind):
            continue
        left = np.where(graph.left[None], x[0][ind, :, None], -np.inf)
        right = np.where(graph.right[None], x[2][ind, None, :], -np.inf)
        middle = left.max(1) + x[1][ind] + right.max(2)
        b = middle.argmax(1)
        pos = np.arange(len(ind))
        a = left[pos, :, b].argmax(1)
        c = right[pos, b, :].argmax(1)
        ensure(graph.left[a, b].all() and graph.right[b, c].all())
        out[ind] = np.column_stack((a, b, c))
    return out


def literal(graph, bank, option):
    w = PREFERENCES[option.weight]
    a = bank[option.source]
    b = bank[option.extra] if option.extra else a
    f = option.fraction
    v = [(u * (1 - f) + d * f) * q for u, d, q in zip(a, b, w, strict=True)]
    return graph.best(v, option.free)
