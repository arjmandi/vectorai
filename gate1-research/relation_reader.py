"""Only packet and prompts enter the relation reader. No source and no passage routing."""

import resource
from time import perf_counter as clock

import numpy as np
from relation_wire import MAGIC, read
from surface_map import project
from surface_public import context, embeddings, nearest, spans
from turn_reader import setup
from turn_wire import initial, posterior


def predict(wire, questions, shared):
    m, tok, p, d, _, _ = shared
    t = clock()
    if wire[:4] != MAGIC:
        raise ValueError("Unknown format")
    pkt = read(wire, p)
    method = pkt["method"]
    q, calls = posterior(pkt, p, "field" if method == "repeat" else method)
    x, idx = initial(pkt["g"], p, q, embeddings(m), pkt["soft"])
    y = context(m, x)
    part = clock()
    u, _, _ = project(y, m, p, d)
    ids = nearest(u, d)
    mid = clock()
    coords = spans(m, tok, ids, questions)
    end = clock()
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite state")
    return dict(
        y=y,
        calls=calls,
        first=idx,
        ids=ids,
        positions=coords,
        read_s=end - t,
        solve_s=part - t,
        lex_s=mid - part,
        qa_s=end - mid,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = predict
    qa_reader.main()
