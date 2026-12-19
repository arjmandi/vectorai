"""Shared projection correction and isolated readout. No data input besides the packet."""

import resource
from time import perf_counter as clock

import numpy as np
from qa_flow import context, probability
from qa_head import inverse, norm
from qa_law import Calibrated
from qa_wire import observe


def soft_image(x, reader, beta=32.0):
    """Continuous lexical mean. No hard choice or record produced here."""
    out = []
    for j in range(0, len(x), 128):
        scores = x[j : j + 128] @ reader.dict[999:].T
        out.append(probability(beta * scores) @ reader.vec[999:])
    return np.concatenate(out)


def corrected(h, reader, p, beta=32.0, alpha=1.0):
    """One public forward projection and a residual step in normalized space."""
    x = observe(h, p)
    mid = soft_image(x, reader, beta)
    restored = observe(context(reader.model, mid), p)
    return norm(x + alpha * (norm(mid - p["center"]) - restored))


def labels(h, reader, p):
    u = corrected(h, reader, p, beta=32.0, alpha=0.25)
    return reader.labels(u + p["center"])


def predict(wire, questions, shared):
    reader, p, laws, _ = shared
    t = clock()
    f = Calibrated(wire, p, reader.model, laws)
    h = f.solve()
    m = clock()
    pred = labels(h, reader, p)
    k = clock()
    positions = reader.coordinates(reader.vec[pred], questions)
    z = clock()
    baseline = reader.labels(inverse(h, p))
    return dict(
        y=h,
        ids=pred,
        positions=positions,
        baseline=baseline,
        solve_s=m - t,
        lex_s=k - m,
        qa_s=z - k,
        read_s=z - t,
        extra_check_s=clock() - z,
        calls=f.rhs_calls,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
