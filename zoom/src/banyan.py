"""Exact whole-book ceilings for preservation of every literal hit."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np

from .acacia import documents
from .azalea_grade import readout
from .guten import WIDTHS, WORD, check
from .ironwood import INF, runs, solve, words

COLUMNS = (
    "hit",
    "physical",
    "ineligible",
    "searched",
    "clauses",
    "alternatives",
    "forced",
    "nodes",
    "forced_failure",
    "moved",
    "lost",
    "max_choices",
)


class Index:
    """Intervals have absolute word addresses. Every search stays inside one passage."""

    def __init__(self, shelf, guard):
        self.texts = tuple(t.lower() for t in shelf.chunks)
        self.guard = guard
        self.ptr = shelf.ptr
        self.cache = {}
        self.cuts = {}
        check(len(guard.cue) == shelf.n)

    def coordinates(self, j):
        if j not in self.cuts:
            bounds = [t.span() for t in WORD.finditer(self.texts[j])]
            check(len(bounds) == self.ptr[j + 1] - self.ptr[j])
            self.cuts[j] = tuple(zip(*bounds, strict=True))
        return self.cuts[j]

    def locate(self, phrase):
        check(bool(phrase.strip()))
        if phrase not in self.cache:
            locations = set()
            for j, text in enumerate(self.texts):
                h = text.find(phrase)
                if h < 0:
                    continue
                start, end = self.coordinates(j)
                offset = int(self.ptr[j])
                while h >= 0:
                    x = bisect_right(start, h) - 1
                    y = bisect_left(end, h + len(phrase))
                    if x >= 0 and y < len(end):
                        check(text[start[x] : end[y]].find(phrase) != -1)
                        locations.add((offset + x, offset + y + 1))
                    h = text.find(phrase, h + 1)
            self.cache[phrase] = tuple(sorted(locations))
        return self.cache[phrase]

    def options(self, phrase, width):
        items = set()
        for a, b in self.locate(phrase):
            if b - a <= width:
                left, right = self.guard.close(a, b)
                if right - left <= width:
                    items.add((left, right))
        return tuple(sorted(items))


def reduce_clauses(docs, target, level):
    clauses = sorted(
        {(t, s) for t, d in enumerate(docs) for s in d} | {(level, target)},
        key=lambda x: (x[0], -len(x[1]), x[1]),
    )
    keep = []
    for t, s in clauses:
        if not any(s in u for _, u in keep):
            keep.append((t, s))
    return tuple(keep)


@dataclass
class Search:
    path: tuple
    forced: int
    nodes: int
    impossible: bool


def extend(z, t, a, b, widths):
    chunk = frozenset(range(a, b))
    nxt = tuple(z[k] if k < t else z[k] | chunk for k in range(3))
    if any(len(nxt[k]) > widths[k] for k in range(t, 3)):
        return None
    return nxt


def search(clauses, widths=WIDTHS):
    """Fixed order allows caching the failing states at each depth separately."""
    clauses = sorted(clauses, key=lambda x: (len(x[1]), x[0]))
    start = (frozenset(),) * 3
    forced = 0
    for level, choices in clauses:
        if not choices:
            return Search((), forced, 0, True)
        if len(choices) > 1:
            break
        first, last = choices[0]
        forced += 1
        start = extend(start, level, first, last, widths)
        if start is None:
            return Search((), forced, 0, True)
    failed = set()
    count = 0

    def branch(i, z):
        nonlocal count
        key = i, z
        if key in failed:
            return ()
        count += 1
        if i == len(clauses):
            return z
        t, choices = clauses[i]
        # An option already present always weakly dominates adding new positions.
        intervals = runs(z[t])
        if any(a <= lft and end <= b for lft, end in choices for a, b in intervals):
            result = branch(i + 1, z)
            if result:
                return result
        else:
            for a, b in choices:
                nxt = extend(z, t, a, b, widths)
                if nxt is not None:
                    result = branch(i + 1, nxt)
                    if result:
                        return result
        failed.add(key)
        return ()

    return Search(branch(forced, start), forced, count, False)


def verify(shelf, guard, docs, mark, spans, path, level):
    check(len(path) == 3 and path[0] <= path[1] <= path[2])
    pieces = tuple(runs(y) for y in path)
    copy = documents(shelf, pieces)
    for i, shown in enumerate(pieces):
        z = readout(shelf, guard, shown, mark, spans)
        check(z[1] == len(path[i]) <= WIDTHS[i] and not z[5] and (i < level or z[0]))
        check(all(any(old in text for text in copy[i]) for old in docs[i]))


def audit(index, shelf, guard, base, mark, spans, prices):
    docs = documents(shelf, base)
    original = tuple(words(p) for p in base)
    physical = solve(original, spans, guard)
    check([x.price for x in physical] == list(prices))
    data = []
    for t, price in enumerate(prices):
        cost = dict.fromkeys(COLUMNS, 0)
        if price == INF:
            cost["ineligible"] = 1
            path = ()
        elif price == 0:
            cost["physical"] = 1
            path = physical[t].path
        else:
            cost["searched"] = 1
            check(set(index.locate(mark.target)) == {(a, b) for a, b, _ in spans})
            tasks = reduce_clauses(docs, mark.target, t)
            clauses = [(r, index.options(s, WIDTHS[r])) for r, s in tasks]
            n = [len(x) for _, x in clauses]
            check(min(n) > 0)
            z = search(clauses)
            cost.update(
                clauses=len(n),
                alternatives=sum(n),
                max_choices=max(n),
                forced=z.forced,
                nodes=z.nodes,
                forced_failure=int(z.impossible),
            )
            path = z.path
        if path:
            verify(shelf, guard, docs, mark, spans, path, t)
            lost = max(len(x - y) for x, y in zip(original, path, strict=True))
            check(bool(lost) == bool(price > 0))
            cost.update(hit=1, moved=int(lost > 0), lost=lost)
        data.append([cost[k] for k in COLUMNS])
    y = np.array(data, "i8")
    check((y[:-1, 0] <= y[1:, 0]).all())
    return y
