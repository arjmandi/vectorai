"""Extends the isolated reader with one new wire protocol. All other code is frozen."""

import relation_full
from angular_wire import read
from relation_law import posterior
from surface_public import context, embeddings
from turn_wire import initial


def restore(w, m, p, static, nets, public):
    pkt = read(w, p)
    q, calls = posterior(pkt, p, public)
    x, idx = initial(pkt["g"], p, q, embeddings(m), pkt["soft"])
    return context(m, x), calls, idx


def main():
    relation_full.restore = restore
    relation_full.main()
