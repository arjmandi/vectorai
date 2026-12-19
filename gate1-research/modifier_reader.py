"""Anonymous first-choice reads from one modifier packet and public arrays only."""

import resource
from time import perf_counter as clock

import numpy as np
from counter_reader import probability
from modifier_wire import dictionary, read
from polarity_reader import setup as public
from surface_public import tokenizer


def setup(root):
    p, model, _ = public(root)
    return p, model, dictionary(tokenizer(root))


def predict(w, queries, shared):
    if queries:
        raise ValueError("First choices only")
    p, model, bank = shared
    t = clock()
    pkt, info = read(w, p, bank)
    start = clock()
    q, calls = probability(pkt, p, model, pkt["method"])
    ids = p["groups"][pkt["g"], q.argmax(1)]
    end = clock()
    return dict(
        ids=ids,
        calls=calls,
        conflicts=info["conflicts"],
        unused=info["unused"],
        read_s=end - t,
        solve_s=end - start,
        tasks=np.asarray(info["tasks"], dtype="i8").reshape(-1, 3),
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = predict
    qa_reader.main()
