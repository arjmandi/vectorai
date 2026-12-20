"""An isolated question read. Every supplied paragraph is reconstructed, including distractors."""

import resource
from time import perf_counter as clock

import numpy as np
import relation_static
from hop_prompts import respond
from modifier_wire import dictionary
from relation_law import model
from string_wire import solve
from surface_map import project
from surface_public import context, embeddings, nearest, spans
from surface_reader import arrays
from text_constraint import alphabet
from turn_reader import setup as calibrated


def setup(root):
    m, tok, p, d, static, nets = calibrated(root)
    p.update(arrays(root / "relation-order.npz"))
    public = model(d, arrays(root / "relation-attention.npz"))
    static, nets = relation_static.join(static, nets, arrays(root / "relation-static.npz"))
    return m, tok, p, d, static, nets, public, dictionary(tok), alphabet(tok)


def lift(packet, assets):
    m, _, p, _, static, nets, public, bank, transitions = assets
    if packet[:4] == relation_static.MAGIC:
        x = relation_static.solve(packet, static, nets)
        first = np.empty(0, int)
        calls = 0
        ok = -1
    else:
        first, meta = solve(packet, p, bank, public, transitions)
        x = context(m, embeddings(m)[first])
        calls = meta["calls"]
        ok = -1 if meta["feasible"] is None else int(meta["feasible"])
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite states")
    return x, first, calls, ok


def predict(packet, questions, assets):
    m, tok, p, d, *_ = assets
    start = clock()
    x, first, calls, ok = lift(packet, assets)
    s = clock()
    u, _, _ = project(x, m, p, d)
    ids = nearest(u, d)
    t = clock()
    coord = respond(tok, ids, questions, lambda *a: spans(m, *a))
    end = clock()
    return dict(
        y=x,
        ids=ids,
        first=first,
        calls=calls,
        feasible=ok,
        positions=coord,
        read_s=end - start,
        solve_s=s - start,
        lex_s=t - s,
        qa_s=end - t,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = predict
    qa_reader.main()
