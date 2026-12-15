"""Reference-only limits for literal semantic zoom and irreversible early commitments."""

import argparse
import heapq
import math
import time

import numpy as np
from rapidfuzz.distance import LCSseq

from src.accounts import WORDS
from src.sequence_kernel import kernel

from .accounts_data import CAPS, HOME, books, refs
from .common import write


class Bound:
    def __init__(self, doc, ref, cap):
        symbols = {}

        def code(x):
            return [symbols.setdefault(s, len(symbols)) for s in x]

        self.reference = code(WORDS.findall(ref.lower()))
        self.source = [code(s) for s in doc.norm]
        self.costs = doc.words.tolist()
        self.cap = cap
        self.rounds = self.solves = 0
        self.n = len(self.source)
        self.m = len(self.reference)
        self.full = [x for s in self.source for x in s]
        self.best = self.optimum()
        self.single = max(
            (self.actual([i]) for i in range(self.n) if self.costs[i] <= self.cap), default=0.0
        )
        # Relax complete sentences and allow an arbitrary deletion mask within the word cap.
        # Each word may contribute more than one normalized token. Even a free subsequence
        # can match no more than the LCS of the entire source with the reference.
        lcs = LCSseq.similarity(self.full, self.reference)
        self.subsequence = 2 * lcs / (self.m + lcs) if self.m else 0
        assert self.single <= self.best + 1.0e-12 <= self.subsequence + 2.0e-12

    def optimum(self, required=()):
        match, y, t = kernel().optimum(
            self.source, self.costs, self.reference, self.cap, list(required)
        )
        self.solves += 1
        self.rounds += t
        return 2 * match / (self.m + y) if self.m + y else 0.0

    def actual(self, idx):
        y = [x for i in idx for x in self.source[i]]
        return (
            2 * LCSseq.similarity(y, self.reference) / (self.m + len(y)) if self.m + len(y) else 0.0
        )

    def pairs(self, other, enumeration=100000, iterations=100):
        """Price the best-compatible short view only when the free short bound cannot prune."""
        choices = [i for i in range(self.n) if self.costs[i] <= self.cap and len(self.source[i])]
        # Nonempty views with zero matches cannot improve on an empty first view.
        # In a tiny optimum every selected unit contributes at least one matched token
        # or dropping that unit improves precision and can only relax nesting.
        support = set(self.reference)
        choices = [i for i in choices if any(x in support for x in self.source[i])]
        order = sorted(choices, key=lambda i: (-self.actual([i]), i))
        from functools import lru_cache

        @lru_cache(maxsize=None)
        def locked(path):
            return other.optimum(path)

        high = (self.best + other.best) / 2.0
        low = other.best / 2.0
        if order:
            low = max(low, (self.single + locked((order[0],))) / 2.0)
        # Only a tiny view that clears 2*low - short_best can improve this incumbent.
        # Removing an included unit i destroys at most its standalone matches. If this
        # is below the required density, removing it helps tiny and relaxes short.
        theta = max(0.0, low - other.best * 0.5 - 1.0e-13)
        length = list(map(len, self.source))
        extras = [LCSseq.similarity(s, self.reference) - theta * len(s) for s in self.source]
        order = [i for i in order if extras[i] >= 0.0]
        tail = np.zeros((1 + len(order), 1 + self.cap))
        for j in reversed(range(len(order))):
            i = order[j]
            c = self.costs[i]
            tail[j] = tail[j + 1]
            tail[j, c:] = np.maximum(tail[j, c:], extras[i] + tail[j + 1, :-c])
        heap = []

        def visit(p, consider, room, amount):
            for z in range(p, len(order)):
                i = order[z]
                left = room - self.costs[i]
                if left < 0:
                    continue
                chosen = tuple(sorted((*consider, i)))
                size = amount + length[i]
                score = self.actual(chosen)
                if score / 2.0 < theta:
                    # Later sentences can contribute no more than their standalone LCS.
                    if (score / 2.0 - theta) * (self.m + size) + tail[z + 1, left] < -1.0e-12:
                        continue
                else:
                    heap.append((-score, chosen))
                    if len(heap) >= enumeration:
                        return False
                if left and not visit(z + 1, chosen, left, size):
                    return False
            return True

        complete = visit(0, (), self.cap, 0)
        heapq.heapify(heap)
        total = len(heap)
        while heap and locked.cache_info().misses < iterations:
            neg, path = heapq.heappop(heap)
            if (other.best - neg) * 0.5 <= low + 1.0e-14:
                if complete:
                    high = low
                break
            if len(path) > 1 and total >= 24:
                if any(
                    (locked((i,)) - neg) * 0.5 <= low + 1.0e-14
                    for i in sorted(path, key=lambda j: -length[j])
                ):
                    continue
            restricted = locked(path)
            assert restricted <= other.best + 1.0e-12
            low = max(low, 0.5 * (restricted - neg))
        else:
            if complete:
                high = max(low, (other.best - heap[0][0]) / 2 if heap else low)
        needed = locked.cache_info().misses
        assert low <= high + 1.0e-12
        return dict(
            lower=low,
            upper=high,
            independent=(self.best + other.best) / 2.0,
            enumerated=total,
            visited=needed,
            closed=math.isclose(low, high, abs_tol=1.0e-12),
            all_enumerated=complete,
        )


def evaluate(split, limit=0, enumeration=100000, iterations=100, anchors=None):
    rows = []
    pairs = []
    summaries = []
    t0 = time.perf_counter()
    if anchors:
        import json

        fixed = json.loads((HOME / f"paths-{split}.json").read_bytes())
    for i, (doc, target) in enumerate(zip(books(split), refs(split), strict=True)):
        if not any(target):
            continue
        row = {}
        for j, t in enumerate(target):
            if not t:
                continue
            u = row[j] = Bound(doc, t, CAPS[j])
            v = dict(
                row=i,
                scale=j,
                words=doc.words.sum(),
                sentences=len(doc.words),
                single=u.single,
                optimal=u.best,
                relaxed=u.subsequence,
                rounds=u.rounds,
            )
            if anchors:
                for key in anchors:
                    sections = fixed[i][key]
                    assert u.actual(sections[j]) <= u.best + 1.0e-12
                    if j == 1:
                        v["locked_" + key] = u.optimum(sections[0])
            rows.append(v)
        if len(row) == 2 and not anchors:
            w = row[0].pairs(row[1], enumeration=enumeration, iterations=iterations)
            pairs.append({"row": i, **w})
            if len(pairs) % 25 == 0:
                print(
                    split,
                    len(pairs),
                    np.mean([z["closed"] for z in pairs]),
                    round(time.perf_counter() - t0, 2),
                    flush=True,
                )
        if limit and i >= limit - 1:
            break
    stem = f"accounts_{split}_" + ("anchor" if anchors else "oracle")
    if limit:
        stem += "_pilot"
    for j, label in enumerate(["tiny", "short", "both"]):
        chosen = [v for v in rows if v["scale"] == j] if j != 2 else pairs
        if not chosen:
            continue

        def mean(key, group=chosen):
            return np.mean([v[key] for v in group]) if key in group[0] else None

        values = [
            "words",
            "sentences",
            "single",
            "optimal",
            "relaxed",
            "rounds",
            "independent",
            "lower",
            "upper",
            "closed",
            "all_enumerated",
            "enumerated",
            "visited",
            *("locked_" + k for k in (anchors or [])),
        ]
        summaries.append(dict(scale=label, n=len(chosen), **{k: mean(k) for k in values}))
        print(summaries[-1], flush=True)
    write(stem, summaries)
    if pairs:
        write(stem + "_nested", [{k: v for k, v in item.items() if k != "row"} for item in pairs])
    np.savez_compressed(
        HOME / (stem + ".npz"),
        rows=np.array([v["row"] for v in rows]),
        scales=np.array([v["scale"] for v in rows]),
        bounds=[v["optimal"] for v in rows],
        ceiling=[v["relaxed"] for v in rows],
        second_rows=[v["row"] for v in rows if v["scale"] == 1],
        **{k: [v["locked_" + k] for v in rows if v["scale"] == 1] for k in (anchors or [])},
    )
    print(split, "seconds", round(time.perf_counter() - t0, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--enumeration", type=int, default=100000)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--anchors", nargs="+")
    a = p.parse_args()
    evaluate(a.split, a.limit, a.enumeration, a.iterations, a.anchors)
