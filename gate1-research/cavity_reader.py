"""Isolated probability probe. Fresh input and parse for every record."""

import resource
from time import perf_counter as clock

from cavity_wire import predict, read
from modifier_reader import setup


def query(buf, queries, shared):
    if queries:
        raise ValueError("Probe stops before QA")
    p, model, bank = shared
    t = clock()
    key, pkt, info = read(buf, p, bank)
    start = clock()
    q, stats = predict(key, pkt, p, model)
    ids = p["groups"][pkt["g"], q.argmax(1)]
    end = clock()
    return dict(
        ids=ids,
        read_s=end - t,
        solve_s=end - start,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        conflicts=info["conflicts"],
        unused=info["unused"],
        **stats,
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = query
    qa_reader.main()
