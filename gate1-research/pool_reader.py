"""Read the independent packet, reconstruct contextual states, and accept fresh questions."""

import resource
from time import perf_counter as clock

from pool_field import Field
from pool_wire import read
from surface_map import project
from surface_public import context, embeddings, nearest, spans
from surface_reader import setup


def predict(wire, questions, shared):
    m, tok, p, d = shared
    t = clock()
    parsed = read(wire, p)
    f = Field(parsed)
    a = clock()
    winner = f.output(f.predict())
    b = clock()
    y = context(m, embeddings(m)[winner])
    mid = clock()
    direction, _, _ = project(y, m, p, d)
    ids = nearest(direction, d)
    start = clock()
    positions = spans(m, tok, ids, questions)
    end = clock()
    return dict(
        y=y,
        ids=ids,
        positions=positions,
        read_s=end - t,
        prior_s=a - t,
        measure_s=b - a,
        solve_s=mid - t,
        lex_s=start - mid,
        qa_s=end - start,
        calls=f.calls,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = predict
    qa_reader.main()


if __name__ == "__main__":
    main()
