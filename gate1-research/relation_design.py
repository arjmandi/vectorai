"""Shared alternatives at each cap. The selector has no questions or target indices."""

from time import perf_counter as clock

import numpy as np
from confidence_blend import signal
from relation_order import shortest
from relation_wire import read, write
from turn_write import sq

MENU = {
    2048: (
        (1, 12, 12.0, "broad"),
        (2, 12, 12.0, "broad"),
        (1, 6, 12.0, "broad"),
        (1, 12, 12.0, "active"),
    ),
    1792: (
        (1, 12, 12.0, "active"),
        (1, 12, 24.0, "active"),
        (2, 12, 24.0, "active"),
        (1, 12, 24.0, "broad"),
    ),
}
MIX = 0.90


def build(h, m, p, d, cap, menu=MENU, blend=MIX):
    start = clock()
    g, x, labels = signal(h, m, p, d, blend)
    energy = sq(h - h.mean(0, dtype="f8"))
    group = shortest(g, p)
    candidates = []
    for level, gain, slope, profile in menu[cap]:
        w, c = write(
            p, g, x, cap, level=level, gain=gain, slope=slope, profile=profile, region=group
        )
        pkt = read(w, p)
        np.testing.assert_array_equal(g, pkt["g"])
        candidates.append((w, c, pkt))
    return dict(candidates=candidates, labels=labels, energy=energy, pre_s=clock() - start)
