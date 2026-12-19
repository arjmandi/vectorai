"""Reference-only selection, decision thresholds and score comparisons for the fixed bank."""

import numpy as np

from .chervil_field import threshold
from .guten import WIDTHS, check
from .kapok_decide import COLUMNS, METHODS, L
from .kapok_learn import FAMILIES, SPECS
from .kapok_response import Response
from .kapok_targets import match
from .lupine_grade import header

LOSS = ("categorical", "identity", "window", "placement", "coarse_placement", "binary")
EXTRAS = ("choices", "issued", "precision", "recall")


def decision(b, truth, rec):
    i, score, logits, outer, support = rec
    check(np.array_equal(support, b.support) and ((outer[:, 1] - outer[:, 0]) >= b.cost).all())
    check(
        (outer[:, 0] <= b.words[:, 0, 0]).all()
        and (outer[:, 1] >= b.words[np.arange(len(b.counts)), b.counts - 1, 1]).all()
    )
    check(logits.shape == (len(b.counts), L))
    right = match(b, truth)
    good = right[i]
    count = header(truth)[4]
    price = b.cost[i]
    feasible = good[:, None] & (price[:, None] <= np.asarray(WIDTHS))
    raw = np.column_stack([good, good & count, feasible])
    check(raw.shape == (len(METHODS), 5))
    return raw, score, right


def thresholds(scores, raw, short):
    check(scores.shape == (len(raw), len(METHODS), len(COLUMNS)))
    yes = np.ones(len(raw), bool)
    return np.asarray(
        [
            [threshold(scores[:, i, j], raw[:, i, 0], short, yes) for j in range(len(COLUMNS))]
            for i in range(len(METHODS))
        ]
    )


def losses(x, geom, y):
    check(isinstance(geom, Response) and x.shape == (len(y), L))
    check((np.add.reduceat(y, geom.ptr[:-1]) <= 1).all())
    v = []
    for score in x.T:
        e = geom.evaluate("complete", score, y).stats
        a = geom.evaluate("windows", score, y).stats[:, 1]
        b = geom.evaluate("screens", score, y).stats[:, 1]
        c = geom.evaluate("coarse", score, y).stats[:, 1] - a
        d = geom.evaluate("identity", score, y).stats[:, 1]
        f = geom.evaluate("binary", score, y).stats[:, 0]
        check(np.allclose(e[:, 1], a + b, rtol=0.0, atol=2.0e-10) and np.min(c) > -1.0e-10)
        v.append([e[:, 0].mean(), d.mean(), a.mean(), b.mean(), c.mean(), f.mean()])
    return np.asarray(v)


def select(raw, loss):
    n = len(raw)
    check(n > 0 and loss.shape == (L, len(LOSS)) and np.isfinite(loss).all())
    winners = []
    table = []
    total = raw.sum(0)
    for family in FAMILIES:
        options = [i for i, (f, _, _) in enumerate(SPECS) if f == family]
        best = min(
            options,
            key=lambda k: (
                -int(total[k, 2:].sum()),
                -int(total[k, 0]),
                round(float(loss[k, 0]), 12),
                k,
            ),
        )
        winners.append(best)
        for k in options:
            f, start, r = SPECS[k]
            table.append(
                dict(
                    name=METHODS[k],
                    family=f,
                    start=start,
                    trees=r,
                    n=n,
                    chosen=int(k == best),
                    literal=int(total[k, 0]),
                    multi_found=int(total[k, 1]),
                    total=int(total[k, 2:].sum()),
                    **{"screen" + str(w): int(total[k, j + 2]) for j, w in enumerate(WIDTHS)},
                    **dict(zip(LOSS, map(float, loss[k]), strict=True)),
                )
            )
    return winners, table


def emissions(raw, scores, cut, verdict, multi):
    issued = (scores >= cut[None]).reshape(len(scores), -1)
    right = issued & np.repeat(raw[:, :, 0], len(COLUMNS), axis=1)
    v = np.repeat(np.stack([issued, right], axis=2), 2, axis=1)
    v[verdict[:, 0], 1::2] = verdict[verdict[:, 0], None, :]
    check((v[:, :, 0] >= v[:, :, 1]).all())
    return np.concatenate([v, (v[:, :, 1] & multi[:, None])[:, :, None]], axis=-1)
