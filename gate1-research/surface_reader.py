"""Only packet and new questions enter. The model and calibrations are public."""

import resource
from time import perf_counter as clock

import numpy as np
from qa_rate import combine
from surface_field import Field, lift
from surface_map import project
from surface_public import embeddings, load, lookup, nearest, spans, tokenizer
from surface_wire import unpack


def arrays(path):
    with np.load(path, allow_pickle=False) as dat:
        return dict(dat)


def setup(root):
    m = load(root)
    tok = tokenizer(root)
    p = combine({**arrays(root / "inverse.npz"), **arrays(root / "regions.npz")})
    d = lookup(embeddings(m), p["center"])
    return m, tok, p, d


def predict(wire, questions, shared):
    m, tok, p, d = shared
    t = clock()
    packet = unpack(wire, p)
    f = Field(p, packet)
    z = f.endpoint()
    y = lift(f, z, m)
    mid = clock()
    u, _, _ = project(y, m, p, d)
    ids = nearest(u, d)
    head = clock()
    positions = spans(m, tok, ids, questions)
    end = clock()
    return dict(
        y=y,
        ids=ids,
        positions=positions,
        calls=f.calls,
        solve_s=mid - t,
        lex_s=head - mid,
        qa_s=end - head,
        read_s=end - t,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = predict
    qa_reader.main()


if __name__ == "__main__":
    main()
