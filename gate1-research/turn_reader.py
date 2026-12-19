"""Decode a single complete packet. Nothing from previous questions is kept."""

import resource
from time import perf_counter as clock

import numpy as np
import turn_static
from surface_map import project
from surface_public import context, embeddings, nearest, spans
from surface_reader import arrays
from surface_reader import setup as surface
from turn_wire import MAGIC, initial, posterior, read


def setup(root):
    m, tok, p, d = surface(root)
    p.update(arrays(root / "turn-centers.npz"))
    static = arrays(root / "turn-static.npz")
    nets = {b: arrays(root / f"turn-net-{b}.npz") for b in turn_static.RATES}
    return m, tok, p, d, static, nets


def restore(w, m, p, static, nets):
    if w[:4] == MAGIC:
        pkt = read(w, p)
        q, calls = posterior(pkt, p)
        x, idx = initial(pkt["g"], p, q, embeddings(m), pkt["soft"])
        y = context(m, x)
    else:
        calls = 0
        y = turn_static.solve(w, static, nets)
        idx = np.empty(0, int)
    return y, calls, idx


def predict(w, questions, shared):
    m, tok, p, d, static, nets = shared
    t = clock()
    y, calls, idx = restore(w, m, p, static, nets)
    part = clock()
    u, _, _ = project(y, m, p, d)
    ids = nearest(u, d)
    mid = clock()
    pos = spans(m, tok, ids, questions)
    end = clock()
    return dict(
        y=y,
        calls=calls,
        first=idx,
        ids=ids,
        positions=pos,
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
