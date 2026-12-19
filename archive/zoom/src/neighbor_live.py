"""Partial reads with no completed score, full rankings or corrected array as input."""

from dataclasses import dataclass

import numpy as np

from .last import CUTS
from .last_live import Fine, best
from .neighbor import COUNTS, FIRST, make

BILL = (0, 1, 2, 5, 6, 7, 9, 10)
FIELDS = tuple(COUNTS[i] for i in BILL)
FORMS = (0, 1, 2)


class Partial(Fine):
    def __init__(self, record):
        super().__init__(record, 8)
        size = self.reader.size()
        self.reader = make(record, "neighbor_live")
        if self.reader.size() != size:
            raise ValueError("Check sign record")

    def full(self, q):
        raise ValueError("No exhaustive access in partial reads")


@dataclass(frozen=True)
class Hit:
    ids: np.ndarray
    scores: np.ndarray
    cost: np.ndarray


def buy(addresses, prepared, plan, cut, form):
    if cut not in range(3) or form not in FORMS or addresses.shape != (FIRST[cut],):
        raise ValueError("Invalid partial request")
    q = prepared
    return Hit(
        *q.reader.serve(
            addresses,
            np.array(plan.packed(), "i"),
            cut,
            form,
            q.center,
            q.slope,
            q.marker,
            q.bias,
            q.table,
        )
    )


def initial(cheap, k):
    return best(cheap, FIRST[CUTS.index(k)])


def winner(pilots, expected):
    timing = []
    for form in FORMS:
        subset = [r for r in pilots if r["form"] == form]
        if (
            len(subset) != expected
            or len(set((x["book"], x["index"], x["repeat"]) for x in subset)) != expected
        ):
            raise ValueError("Incomplete pilot")
        t = [r["seconds"] for r in subset]
        if not np.all(np.isfinite(t)) or min(t) <= 0:
            raise ValueError("Invalid elapsed time")
        timing.append(dict(form=form, calls=expected, seconds=sum(t), median=float(np.median(t))))
    return min(timing, key=lambda x: (x["seconds"], x["form"]))
