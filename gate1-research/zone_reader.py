"""Reconstruct selected zone records without importing a writer or a grading function."""

import numpy as np
import relation_static
from counter_reader import probability
from surface_public import context, embeddings
from turn_wire import initial
from zone_wire import read


def restore(w, m, p, static, nets, public):
    if w[:4] == relation_static.MAGIC:
        return relation_static.solve(w, static, nets), 0, np.empty(0, int)
    z = read(w, p)
    q, calls = probability(z, p, public, z["method"])
    start, ids = initial(z["g"], p, q, embeddings(m), z["soft"])
    return context(m, start), calls, ids


def main():
    import relation_full
    from counter_head import Individual

    relation_full.Head = Individual
    relation_full.restore = restore
    relation_full.main()


if __name__ == "__main__":
    main()
