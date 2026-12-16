"""One live retrieval, with no reference text or queries from other requests."""

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from .spectrum_audit import DEPTHS, PRIMARY, RULES, SCHEMES, SEED, acquire, calibrate, draw
from .spectrum_reader import CHEAP, CUT, DENSE, DEPTH, FAMILIES, PLAIN, TARGET, dense, top

CLOCKS = ("total", "nominate", "order", "score", "returning")
CHARGES = ("depth", "proposed", "rounds", "bytes")
COLS = (*CLOCKS, *CHARGES, "slot")
OLD = ("direct_32", "pairs_64", "pairs_256")
BASIC = ("lexical", "expanded")
STATIC = (*FAMILIES, "scan")
FIXED = tuple("first_" + str(m) for m in DEPTHS)
WORKS = tuple("transfer_" + k for k in SCHEMES)
QUEUE = tuple("queue_" + k for k in RULES)
MENU = (*OLD, *BASIC, *STATIC, *FIXED, *WORKS, *QUEUE)
MAIN = "queue_" + PRIMARY


def trial(books, seed=SEED):
    """Audits are in the first block of both passes. Reverse within each block."""
    picks = draw(books, np.random.default_rng(seed))
    keep = np.zeros(len(books), bool)
    keep[picks] = True
    return picks, keep


def schedule(selected, n, seed=27530):
    if selected.ndim != 1 or selected.dtype.kind != "b" or n < 1:
        raise ValueError("Check request list")
    rng = np.random.default_rng(seed)
    halves = [rng.permutation(np.flatnonzero(selected == v)) for v in (True, False)]
    permutations = [rng.permutation(n) for _ in selected]
    for r, step in enumerate((1, -1)):
        for phase, block in enumerate(halves):
            for i in block[::step]:
                for pos, j in enumerate(permutations[i][::step]):
                    yield r, phase, int(i), int(j), pos


@dataclass
class Reply:
    keys: tuple
    items: tuple
    clock: tuple
    charges: tuple
    calibration: float | None = None

    def audit(self, docs):
        k = self.keys
        count, proposed, rounds, bytes_ = self.charges
        t = self.clock
        if (
            len(k) != CUT
            or len(set(k)) != CUT
            or min(k) < 0
            or max(k) >= len(docs)
            or tuple(docs[i].encode("utf-8") for i in k) != self.items
            or sum(map(len, self.items)) != bytes_
            or not 0 <= count <= proposed <= len(docs)
            or not 0 <= rounds <= len(DEPTHS)
            or (rounds > 0) != (count > 0)
            or len(t) != len(CLOCKS)
            or t[0] != sum(t[1:])
            or min(t) < 0
            or t[0] <= 0
            or (self.calibration is not None and np.isnan(self.calibration))
        ):
            raise ValueError("Invalid service receipt")


class Reader:
    def __init__(self, book, docs, native, before):
        self.book = book
        self.docs = docs
        self.native = native
        self.before = before

    def reply(self, s, key, threshold=None):
        """For a queue policy only, None requests a full calibration reading."""
        if key in OLD:
            r = self.before.reply(s, key)
            # The old service builds three dense channels on all paragraphs
            # before applying the tree on its own shortlist.
            m = len(self.docs)
            return Reply(r.ids, r.text, r.elapsed, (m, m, 1, r.charges[-1]))
        start = perf_counter_ns()
        b = self.book
        p = b.request(s, key in PLAIN or key == "lexical")
        proposed = len(p.ids)
        nom = perf_counter_ns()
        depth = rounds = 0
        z = None
        if key in BASIC:
            ordered = nom
            ids = p.ids[:CUT]
        elif key in STATIC:
            ordered = nom
            tree = self.native[TARGET if key == "scan" else key]
            y = tree.read(b.design(key, s, p, None))
            if key in DENSE or key == "scan":
                depth = proposed = len(self.docs) if key == "scan" else DEPTH
                rounds = 1
            ids = top(p.ids, y)
        else:
            x = self.native[CHEAP].read(p.sparse)
            order = np.lexsort((p.ids, -x))
            seq = p.ids[order]
            cheap = x[order]
            ordered = perf_counter_ns()
            q = dense(b.tables["sse"], s)
            field = b.field.ask(q, False, True)
            tree = self.native[TARGET]

            def read(lo, hi):
                nonlocal rounds
                rounds += 1
                feat = b.design(TARGET, s, p, order[lo:hi], field)
                return tree.read(feat)

            if key in FIXED:
                paid = read(0, DEPTHS[FIXED.index(key)])
            elif key in QUEUE or key in WORKS:
                rule = key[6:] if key in QUEUE else PRIMARY
                if threshold is None:
                    if key not in QUEUE:
                        raise ValueError("Missing validation threshold")
                    paid = read(0, DEPTH)
                    z = calibrate(seq, cheap, paid, rule)
                elif threshold == np.inf:
                    paid = read(0, DEPTH)
                else:
                    paid = acquire(rule, threshold, cheap, read)
            else:
                raise ValueError("Unknown population rule")
            depth = len(paid)
            ids = top(seq[:depth], paid)
        scored = perf_counter_ns()
        selected = tuple(map(int, ids))
        items = tuple(self.docs[i].encode("utf-8") for i in selected)
        end = perf_counter_ns()
        times = end - start, nom - start, ordered - nom, scored - ordered, end - scored
        return Reply(selected, items, times, (depth, proposed, rounds, sum(map(len, items))), z)
