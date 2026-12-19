"""Fresh questions through independent choices of representation and depth."""

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from .last_live import best
from .rapid import (
    ENCODERS,
    LAYERS,
    LOOKS,
    MAX,
    NOMINAL,
    Plan,
    coefficient,
    price,
    purchase,
    ranking,
)

CLOCKS = ("seconds", "encoding", "lexical", "scoring", "returning")
CHARGES = ("depth", "positions", "proposed", "bytes")
DIMS = (*CLOCKS, *CHARGES, "order")
CUT = 8


@dataclass(frozen=True)
class FullRead:
    mode: str
    rule: str = "full"
    layer: str = "plain"

    @property
    def name(self):
        return "all_" + self.mode


def fixed(k, layer, depth=NOMINAL):
    return Plan("fixed", depth, k, layer)


PRIMARY = fixed("faces", "relative")
DIRECT = fixed("original", "plain")
FULL = FullRead("original")
BM = fixed("bm", "bm")
LEXICAL = fixed("lex", "lex")
VARIABLE = (
    *(Plan("positions", MAX, "faces", "relative", n) for n in (1024, 2048, 4096, 8192, 16384)),
    *(Plan("mass", MAX, "faces", "relative", x) for x in (0.50, 0.65, 0.80, 0.90, 0.95)),
)
PREFIX = tuple(fixed("faces", "relative", n) for n in LOOKS)
PRIOR = tuple(Plan("prior", MAX, "faces", "relative", n) for n in LOOKS)
OPTIONS = tuple(
    dict.fromkeys(
        [
            BM,
            *(FullRead(m) for m in ENCODERS),
            *(fixed(m, f) for m in ENCODERS for f in ("plain", *LAYERS)),
            *(fixed("lex", "lex", n) for n in LOOKS),
            *PREFIX,
            *PRIOR,
            *VARIABLE,
        ]
    )
)
NAMES = tuple(p.name for p in OPTIONS)


def issue(b, n, repeats):
    if n < 1 or repeats not in (1, 2):
        raise ValueError("Check batch")
    rng = np.random.default_rng(451 + b)
    cases = rng.permutation(n)
    tables = [rng.permutation(len(OPTIONS)) for _ in range(n)]
    for r in range(repeats):
        step = 1 - 2 * r
        for i in cases[::step]:
            for j, k in enumerate(tables[i][::step]):
                yield r, int(i), int(k), j


@dataclass
class Reply:
    ids: tuple
    text: tuple
    elapsed: tuple
    charges: tuple

    def audit(self, docs):
        if (
            len(self.ids) != CUT
            or len(set(self.ids)) != CUT
            or min(self.ids) < 0
            or max(self.ids) >= len(docs)
            or tuple(docs[i].encode("utf-8") for i in self.ids) != self.text
            or self.elapsed[0] != sum(self.elapsed[1:])
            or min(self.elapsed) < 0
            or self.elapsed[0] == 0
            or min(self.charges) < 0
            or self.charges[0] > self.charges[2]
            or self.charges[3] != sum(map(len, self.text))
        ):
            raise ValueError("Invalid service result")


class Reader:
    def __init__(self, tokenize, ask, classifier, book, prepared):
        self.tokenize = tokenize
        self.ask = ask
        self.net = classifier
        self.book = book
        self.prepared = prepared

    def reply(self, s, option):
        start = perf_counter_ns()
        b, mode, f = self.book, option.mode, option.layer
        if mode != "bm":
            z = self.tokenize.single(s)
            if mode != "lex":
                q = self.ask[mode](z)[0]
        ready = perf_counter_ns()
        base = None
        if option.rule == "full":
            size = len(b.raw)
        elif mode == "bm":
            result = best(b.links.single(s), CUT)
            size = len(b.raw)
        else:
            size = option.depth
            initial, value = b.proposals(s, size)
            if f != "plain":
                base = b.features(z[0], initial, value)
            prior = self.net["lex", "lex"] if option.rule in ("mass", "prior") else None
            slots = purchase(option, b.length[initial], base, prior)
            selected = initial[slots]
            if base is not None:
                base = base[slots]
        ranked = perf_counter_ns()
        if option.rule == "full":
            y = self.prepared[mode].record.full(q, NOMINAL)
            result = best(y, CUT)
            depth = size
            positions = int(b.ptr[-1])
        elif mode in ("bm", "lex"):
            if mode == "lex":
                result = ranking(selected, coefficient(self.net["lex", "lex"], base))
            depth = positions = 0
        else:
            op = self.prepared[mode]
            if f == "plain":
                y = op.scores(q, selected)
            else:
                extra = (
                    op.scores(q, selected)[:, None] if f == "mean" else op.field(q, selected, z[0])
                )
                y = coefficient(self.net[mode, f], price(base, f, extra))
            result = ranking(selected, y)
            depth = len(selected)
            positions = int(b.length[selected].sum())
        final = perf_counter_ns()
        ids = tuple(map(int, result))
        text = tuple(b.raw[k].encode("utf-8") for k in ids)
        stop = perf_counter_ns()
        times = (stop - start, ready - start, ranked - ready, final - ranked, stop - final)
        return Reply(ids, text, times, (depth, positions, size, sum(map(len, text))))
