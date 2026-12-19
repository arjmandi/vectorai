"""Only the continuous projection blend changes. Previously seen development passages."""

from time import perf_counter as clock

import numpy as np
from confidence_panel import run
from confidence_report import main as report
from drop_planes import responses
from qa_flow import probability
from qa_head import norm
from surface_map import project
from surface_observe import votes
from surface_public import directions, nearest
from turn_range import shortest
from turn_wire import read, write
from turn_write import DESIGNS, sq


def signal(h, m, p, d, blend=0.7):
    u, a, e = project(h, m, p, d)
    g = votes(a, probability(-e / 4.0), p)
    v = norm((1.0 - blend) * directions(h, p) + blend * u)
    return g, responses(g, v, d, p), nearest(u, d)


def generate(h, m, p, d, cap, rate):
    assert rate == 13
    t = clock()
    g, x, labels = signal(h, m, p, d)
    energy = sq(h - h.mean(0, dtype="f8"))
    group = shortest(g, p["count"])
    candidates = []
    for level, gain in DESIGNS:
        w, c = write(p, g, x, cap, level=level, gain=gain, slope=12.0, region=group)
        pkt = read(w, p)
        np.testing.assert_array_equal(g, pkt["g"])
        candidates.append((w, c, pkt))
    return dict(candidates=candidates, labels=labels, energy=energy, pre_s=clock() - t)


if __name__ == "__main__":
    run(generate, "blend")
    report("blend")
