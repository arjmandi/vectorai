"""One isolated forward pass from paid bytes and fresh questions, all QA windows scanned."""

import resource
from time import perf_counter as clock

import numpy as np
import relation_static
from relation_head import Head
from relation_law import model, posterior
from relation_wire import MAGIC, read
from surface_map import project
from surface_public import context, embeddings, nearest
from surface_reader import arrays
from turn_reader import setup as calibrated
from turn_wire import initial


def setup(root):
    m, tok, p, d, static, nets = calibrated(root)
    p.update(arrays(root / "relation-order.npz"))
    public = model(d, arrays(root / "relation-attention.npz"))
    static, nets = relation_static.join(static, nets, arrays(root / "relation-static.npz"))
    head = Head(m)
    return m, tok, p, d, static, nets, public, head


def restore(w, m, p, static, nets, public):
    if w[:4] == MAGIC:
        pkt = read(w, p)
        q, calls = posterior(pkt, p, public)
        x, idx = initial(pkt["g"], p, q, embeddings(m), pkt["soft"])
        y = context(m, x)
    else:
        calls = 0
        y = relation_static.solve(w, static, nets)
        idx = np.empty(0, int)
    return y, calls, idx


def predict(wire, questions, shared):
    m, tok, p, d, static, nets, public, head = shared
    t = clock()
    y, calls, idx = restore(wire, m, p, static, nets, public)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite state")
    part = clock()
    u, _, _ = project(y, m, p, d)
    ids = nearest(u, d)
    mid = clock()
    pos = head.spans(tok, ids, questions)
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
        peak_mlx=head.peak(),
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = predict
    qa_reader.main()
