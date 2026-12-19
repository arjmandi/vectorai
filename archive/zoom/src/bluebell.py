"""Immutable sentence views, coarsest first, at three fixed word prices."""

import re
from collections import Counter
from dataclasses import dataclass

from .azalea_scope import Guard
from .freesia import GAP, message
from .guten import WIDTHS, check
from .lilac import ANSWERS

STOP = frozenset(
    """a an the are was were is be been it its they their this that those these do does did have had has
which what when who how where in of on at and or to for as by with would could should will can if from there then
all about some any more into than them you your likely possible person one might most according given passage""".split()
)
WORD = re.compile(r"\S+")
CONTENT = re.compile(r"[^\W_]+")
PROBES = ("base", "order0", "order1", "order2", "support0", "support1", "support2")
LEVELS = (0, *WIDTHS)


@dataclass(frozen=True)
class View:
    limit: int
    sections: tuple
    ranges: tuple
    spans: tuple
    bits: tuple
    count: int
    cues: int

    def rendered(self):
        return GAP.join(self.bits)


def terms(text):
    return set(CONTENT.findall(text.casefold())) - STOP


def choose(lengths, scores, required, budget):
    """0/1 additional sentence selection. Prefer earlier units on an exact tie."""
    check(
        len(lengths) == len(scores) and all(t > 0 for t in lengths) and all(x > 0 for x in scores)
    )
    left = budget - sum(lengths[i] for i in required)
    check(left >= 0)
    mask = sum(1 << (len(lengths) - i - 1) for i in required)
    best = [(0, mask)] * (left + 1)
    for i, (p, v) in enumerate(zip(lengths, scores, strict=True)):
        if i not in required:
            for j in range(left, p - 1, -1):
                old, prior = best[j - p]
                best[j] = max(best[j], (old + v, prior | (1 << (len(lengths) - i - 1))))
    return tuple(i for i in range(len(lengths)) if best[left][1] >> (len(lengths) - i - 1) & 1)


def paths(item):
    source = item.passage
    raw = list(WORD.finditer(source))
    guard = Guard.make([m[0] for m in raw])
    n = len(raw)
    offsets = list(map(int, guard.bounds))
    lengths = [b - a for a, b in zip(offsets, offsets[1:], strict=False)]
    q = terms(item.question)
    overlap = [
        q & terms(source[raw[a].start() : raw[b - 1].end()])
        for a, b in zip(offsets, offsets[1:], strict=False)
    ]
    freq = Counter(w for row in overlap for w in row)
    scores = [
        4096 * sum(1 + 12 // freq[w] for w in row) + 8192 * int(guard.blocked[i]) + lengths[i]
        for i, row in enumerate(overlap)
    ]
    check(sum(lengths) == n and 0 < n <= WIDTHS[-1])
    selected = ()
    out = []
    for limit in LEVELS:
        more = choose(lengths, scores, selected, limit)
        check(set(selected) <= set(more))
        selected = more
        unit = []
        for i in more:
            a, b = offsets[i : i + 2]
            if unit and unit[-1][1] == a:
                unit[-1] = (unit[-1][0], b)
            else:
                unit.append((a, b))
        check(all(guard.close(a, b, True) == (a, b) for a, b in unit))
        chars = tuple(
            (raw[a].start() if a else 0, raw[b - 1].end() if b < n else len(source))
            for a, b in unit
        )
        pieces = tuple(source[a:b] for a, b in chars)
        for (u, v), (a, b), text in zip(unit, chars, pieces, strict=True):
            check(
                len(text.split()) == v - u
                and source.encode("utf-8")[
                    len(source[:a].encode("utf-8")) : len(source[:b].encode("utf-8"))
                ]
                == text.encode("utf-8")
            )
        count = guard.inspect(unit)
        check(
            count["partial"] == count["broken"] == 0
            and count["words"] == sum(lengths[i] for i in more) <= limit
        )
        out.append(View(limit, more, tuple(unit), chars, pieces, count["words"], count["markers"]))
    check(out[-1].bits == (source,) and out[0].bits == ())
    return tuple(out)


def prompts(question, pieces):
    original = message(question, pieces)
    result = [(original, ANSWERS)]
    for i in range(3):
        label = ", ".join(ANSWERS[i:] + ANSWERS[:i])
        instruction = "Answer using one of these choices. " + label + "."
        result.append((instruction + "\n" + original, ANSWERS))
    for label in ANSWERS:
        instruction = (
            "Is the proposed answer to the question correct given the excerpts? Reply yes or no."
        )
        q = (
            instruction
            + "\n"
            + GAP.join(pieces)
            + "\nQuestion. "
            + question
            + "\nProposed answer. "
            + label
            + "\nAnswer."
        )
        result.append((q, ANSWERS[:2]))
    check(len(result) == len(PROBES))
    return result
