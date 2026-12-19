"""The isolated reader returns states and two answers per prompt, with no passage access."""

import resource
from time import perf_counter as clock

import numpy as np
import relation_static
from cavity_wire import predict, read
from counter_head import Individual
from modifier_wire import dictionary
from scope_bind import answers
from surface_map import project
from surface_public import context, embeddings, nearest
from turn_wire import initial


def setup(root):
    import relation_full

    relation_full.Head = Individual
    org = relation_full.setup(root)
    return (*org, dictionary(org[1]))


def respond(buf, questions, shared):
    m, tok, p, d, static, nets, public, head, bank = shared
    t = clock()
    if buf[:4] == relation_static.MAGIC:
        x = relation_static.solve(buf, static, nets)
        first = np.empty(0, int)
        calls = unused = 0
    else:
        key, pkt, details = read(buf, p, bank)
        prob, meta = predict(key, pkt, p, public)
        emb, first = initial(pkt["g"], p, prob, embeddings(m), pkt["soft"])
        x = context(m, emb)
        calls, unused = meta["calls"], details["unused"]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite state")
    s = clock()
    u, _, _ = project(x, m, p, d)
    ids = nearest(u, d)
    l0 = clock()
    pos = answers(tok, ids, questions)
    q0 = clock()
    qa = head.spans(tok, ids, questions)
    end = clock()
    return dict(
        y=x,
        ids=ids,
        first=first,
        calls=calls,
        unused=unused,
        positions=pos,
        model=qa,
        read_s=end - t,
        solve_s=s - t,
        lex_s=l0 - s,
        bind_s=q0 - l0,
        qa_s=end - q0,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_mlx=head.peak(),
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = respond
    qa_reader.main()
