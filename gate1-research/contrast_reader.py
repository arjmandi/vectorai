"""A common inverse of a charged prefix and a variable sequence of continuous contrasts."""

import resource
from time import perf_counter as clock

import numpy as np
from contrast_wire import restore
from hop_reader import setup
from scope_bind import answers
from surface_map import project
from surface_public import context, embeddings, nearest, spans


def predict(packet, questions, assets):
    m, tok, p, d, *_ = assets
    start = clock()
    first, frame, _ = restore(packet, assets)
    y = context(m, embeddings(m)[first])
    lift = clock()
    u, _, _ = project(y, m, p, d)
    ids = nearest(u, d)
    lex = clock()
    locations = answers(tok, ids, questions)
    split = clock()
    neural = spans(m, tok, ids, questions)
    end = clock()
    return dict(
        y=y,
        ids=ids,
        first=first,
        positions=locations,
        model=neural,
        alternatives=frame.labels,
        assigned=frame.order,
        valid=int(np.isfinite(y).all()),
        read_s=end - start,
        solve_s=lift - start,
        lex_s=lex - lift,
        bind_s=split - lex,
        qa_s=end - split,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = predict
    qa_reader.main()
