"""Record-only date reader. A nominal direct model enforces unique sign matches."""

import numpy as np
import relation_static
from angular_wire import MAGIC as BASE
from angular_wire import inspect, read
from qa_wire import HEADER
from relation_law import posterior
from surface_public import context, embeddings
from turn_wire import finish, initial, values
from turn_wire import posterior as recurrence

MAGIC = b"VAC1"
REPEATED = ("row", "once", "fast", "direct", "damped", "exact")
DIRECT = ("prior", "nominal", "position", "single", "frozen", "stack", "deep", "tied", *REPEATED)
METHODS = (*DIRECT, "field")


def tag(w, method, soft):
    f, b = inspect(w)
    fields = list(f)
    fields[0], fields[2], fields[11] = MAGIC, METHODS.index(method), int(soft)
    return finish(fields, b)


def flat(w):
    if len(w) < 32:
        raise ValueError("Truncated header")
    f = list(HEADER.unpack_from(w))
    if f[0] != MAGIC or f[2] >= len(METHODS) or f[6] != len(w):
        raise ValueError("Invalid date record")
    body = w[32 : 32 + f[7]]
    if len(body) != f[7] or finish(f, body) != w:
        raise ValueError("Invalid length, checksum or padding")
    method = METHODS[f[2]]
    f[0], f[2] = BASE, 0
    base = finish(f, body)
    inspect(base)
    return method, base


def compatible(p, pkt):
    sample = values(p, pkt["g"], pkt["level"], pkt["gain"])
    expected = sample["expected"] - pkt["center"][:, None, :] / 1024
    agree = (np.where(expected >= 0, 1, -1) * pkt["signs"][:, None, :] >= 0).all(2)
    return agree & (p["groups"][pkt["g"]] > 0)


def unique_or_prior(q, match):
    exact = match.sum(1) == 1
    return np.where(exact[:, None], match, q).astype(q.dtype)


def probability(pkt, p, public, method):
    if method in REPEATED:
        return recurrence(pkt, p, method)
    if method == "nominal":
        q, calls = posterior(pkt, p, public, "prior")
        return unique_or_prior(q, compatible(p, pkt)), calls
    if method not in METHODS:
        raise ValueError("Unregistered choice")
    return posterior(pkt, p, public, method)


def restore(w, m, p, static, nets, public):
    if w[:4] == relation_static.MAGIC:
        return relation_static.solve(w, static, nets), 0, np.empty(0, int)
    method, base = flat(w)
    pkt = read(base, p)
    q, calls = probability(pkt, p, public, method)
    x, idx = initial(pkt["g"], p, q, embeddings(m), pkt["soft"])
    return context(m, x), calls, idx


def main():
    import relation_full
    from counter_head import Individual

    relation_full.Head = Individual
    relation_full.restore = restore
    relation_full.main()
