"""Choose links when an entire price-optimal release is unaffordable."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .gallery import charge, engine
from .native import extension
from .scroll import money


@dataclass
class Views:
    show: np.ndarray
    gain: np.ndarray
    words: np.ndarray
    runs: np.ndarray
    paid: np.ndarray

    @classmethod
    def from_mask(cls, data, fee, limits, include):
        display = data.expand(include, fee)
        words, runs, invoice = charge(data.boundaries, display, fee)
        if np.any(invoice > limits) or np.any(display[:-1] & ~display[1:]):
            raise ArithmeticError("Invalid invoice or lost words")
        return cls(display, include @ data.mass, words, runs, invoice)


def priority(data, fee, kind):
    if kind == "high":
        return np.argsort(-data.mass, kind="stable")
    if kind not in ("short", "local"):
        raise ValueError("Check ordering")
    c = data.chain(fee if kind == "local" else 0)
    return engine().sequence(np.column_stack([c.cost, c.gain]))[0]


def decide(data, fee, limits, order=None, policy=0):
    if order is None:
        order = np.arange(len(data.mass))
    x, paid = extension("gallery_buy").buy(
        data.boundaries,
        data.positions,
        data.mass,
        index(fee),
        money(limits),
        money(order),
        index(policy),
    )
    return x.view(bool), paid


def purchase(data, fee, limits, order=None, policy=0):
    include, paid = decide(data, fee, limits, order, policy)
    row = Views.from_mask(data, fee, limits, include)
    if not np.array_equal(paid, row.paid):
        raise ArithmeticError("Reconstructed invoice differs")
    return row


def menu(data, fee, limits):
    """Expand first by the exact path, then by each of six hard-budget rules."""
    chain = data.chain(fee)
    solution = chain.solve()
    track = solution.frontier()
    selected, minimum, upper = track.cap(money(limits) + fee)
    full = Views.from_mask(data, fee, limits, selected)
    if not np.array_equal(full.gain, minimum):
        raise ArithmeticError("Unexpected gain")
    rows = dict(price=full, fill=purchase(data, fee, limits, track.order))
    for mode in ("high", "short", "local"):
        rows[mode] = purchase(data, fee, limits, priority(data, fee, mode))
    rows["current"] = purchase(data, fee, limits, None, 1)
    rows["bridge"] = purchase(data, fee, limits, None, 2)
    if any(np.any(upper + 1e-3 < r.gain) for r in rows.values()):
        raise ArithmeticError("Upper bound exceeded by a feasible display")
    return rows, upper, track
