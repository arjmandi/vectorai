"""Live second-reader adapter. Call the specialist only on fully purchased statements."""

import numpy as np

from .clause_bert import Combine
from .obligation import Inputs, odds
from .opinion_buy import buy, classes, order, primary
from .opinion_law import blend, show


def select(book, law, views, left, right, costs, key):
    if key == "attainable":
        gain = primary(book, law, views)
    elif key == "class_change":
        gain = 0.5 * abs(classes(left) - classes(right)).sum(-1)
    else:
        raise ValueError("This service implements the two frozen policies only")
    return buy(order(book.text), costs, gain, [8])[0]


def specialize(book, work, active, net, report=None):
    if active.dtype != bool or active.shape != (len(book), len(book.keys)):
        raise ValueError("Specify a document and statement mask")
    now = [w for w in work if active[w.doc, w.topic]]
    out = Combine(len(book), book.ptr[-1], len(book.keys))
    for k in range(0, len(now), 4):
        b = now[k : k + 4]
        out.add(b, *net(b))
        if report is not None and k % 256 == 0:
            report(k, len(now))
    if not np.array_equal(
        out.mass > 0, np.repeat(active, np.diff(book.ptr), axis=0)
    ) or not np.array_equal(out.w > 0, active):
        raise ValueError("Incomplete or unpurchased scores")
    a, b = out.finish(strict=False)
    return (
        Inputs.external(book, odds(a), np.log(np.clip(b, 1e-14, 1))),
        len(now),
        sum(len(w.ids) for w in now),
    )


def reviewed(book, prior, mask, reading, active, params):
    law = blend(book, prior, reading, **params, active=active)
    return law, show(book, law, mask, active)


def check_observations(book, active, seen, expected):
    """Verify that no paid predictions change when other topics are hidden."""
    available = np.repeat(active, np.diff(book.ptr), axis=0)
    changed = (seen["guess"][active] != expected["guess"][active]).sum()
    delta = {
        k: float(np.max(abs(seen[k][available] - expected[k][available]), initial=0))
        for k in ("prob", "p", "q")
    }
    delta.update(
        {
            k: float(np.max(abs(seen[k][active] - expected[k][active]), initial=0))
            for k in ("mentioned", "positive")
        }
    )
    return int(changed), max(delta.values())
