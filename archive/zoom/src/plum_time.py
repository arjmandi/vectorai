"""Time the complete score-to-address decision, including integer mass construction."""

from dataclasses import replace
from time import perf_counter as clock

import numpy as np

from .address_kernel import kernel
from .olive import TESTS
from .plum import BITS, MEASURES, READERS, RULES, TEMPERATURE, Source, probabilities, tickets
from .rowan import LIMIT, check

METHODS = (*RULES, *TESTS)


def controls(records):
    values = {(r["reader"], r["rule"]): float(r["temperature"]) for r in records}
    check(len(records) == len(values) == len(READERS) * len(RULES))
    return {rule: np.array([values[k, rule] for k in READERS]) for rule in RULES}


def schedule(n):
    check(n in (1, 5))
    rng = np.random.default_rng(2026121801)
    return [tuple(map(str, rng.permutation(METHODS))) for _ in range(n)]


def short(offers, n):
    return replace(
        offers, **{k: getattr(offers, k)[:n] for k in ("scores", "original", "paid", "pages")}
    )


def build(offers, pages, docs, normalize):
    result = {}
    fees = {}
    for rule in ("word", "position"):
        t = clock()
        library = {}
        for page in pages:
            i, j = offers.ptr[page : page + 2]
            library[int(page)] = Source.make(
                docs[page],
                offers.span[i:j],
                normalize,
                use_words=rule == "word",
                use_positions=rule == "position",
            )
        fees[rule] = clock() - t
        result[rule] = library
    return result, fees


def endpoint(offers):
    n, m, k, _ = offers.scores.shape
    out = np.empty((m * n, 2), np.int16)
    data = offers.scores.reshape(n * m, k, 2)
    for start in range(0, n * m, 64):
        v = data[start : start + 64]
        z = np.zeros((len(v), k + 1, 2), "f")
        z[:, 1:] = np.where(np.isfinite(v), v, -5000.0)
        e = np.zeros((len(v), 5), "i")
        e[:, 0] = np.arange(len(v))
        e[:, 1] = 1
        e[:, 2] = k + 1
        out[start : start + len(v)] = kernel().decode(z, e, LIMIT)[:, 1:3]
    return out.reshape(n, m, 2)


def solve(offers, library, temperatures, method, depth=BITS[0]):
    check(method in METHODS)
    n, m = offers.scores.shape[:2]
    stopped = np.zeros((n, m), bool)
    if method == "endpoint":
        return endpoint(offers), stopped
    rule = method if method in RULES else "word"
    temperature = temperatures[rule]
    index = library["position" if rule == "position" else "word"]
    mode = TESTS.index(method) + 1 if method in TESTS else (6 if rule == "bag" else 0)
    out = np.full((n, m, 2), -1, np.int16)
    for page, _, ix, y in offers.batches():
        source = index[page]
        table = source.positions if rule == "position" else source.words
        v = source.combine(y.reshape(-1, y.shape[2], 2))
        _, c = probabilities(v, np.tile(temperature, len(ix)))
        w = tickets(c, depth)
        result = table.read(v, w, mode)
        j = 1 if mode == 6 else 2
        out[ix] = source.intervals(result[:, j]).reshape(len(ix), m, 2)
        if method in TESTS:
            stopped[ix] = (result[:, 5 + mode] > 0).reshape(len(ix), m)
    check((out >= 0).all())
    return out, stopped


def audit(arrays, temperatures, method, amount, depth=BITS[0]):
    rule = method if method in RULES else "word"
    t = np.array([TEMPERATURE.index(v) for v in temperatures[rule]])
    ix = np.arange(len(t))
    d = BITS.index(depth)
    # Index the reader and temperature axes together, retaining question order.
    z = arrays["picks"][:amount, ix, t, d, RULES.index(rule)]
    stops = np.zeros(z.shape[:2], bool)
    if method in TESTS:
        stops = arrays["info"][:amount, ix, t, d, MEASURES.index(method)] > 0
    check(z.shape == (amount, len(ix), 2))
    return z, stops
