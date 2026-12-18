"""Reference-only evaluation. No candidate placement, answer or field may import this module."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .azalea_scope import contains, spread
from .guten import WIDTHS, check


@dataclass(frozen=True)
class Mark:
    idx: int
    long: tuple | None
    short: tuple | int | None


def annotation(ann, j, candidates):
    a = ann["long_answer"][j]
    idx = int(a["candidate_index"])
    unit = None
    if idx >= 0:
        unit = (int(a["start_token"]), int(a["end_token"]))
        check(idx < len(candidates) and unit == tuple(candidates[idx][:2]))
    else:
        check(a["start_token"] < 0 and a["end_token"] < 0)
    verdict = ann["yes_no_answer"][j]
    check(verdict in (-1, 0, 1))
    seq = ann["short_answers"][j]
    spans = tuple(sorted(set(zip(seq["start_token"], seq["end_token"], strict=True))))
    check(not (spans and verdict >= 0))
    check(all(0 <= i < t for i, t in spans))
    return Mark(idx, unit, spans or (int(verdict) if verdict >= 0 else None))


@dataclass(frozen=True)
class Truth:
    marks: tuple
    long: tuple
    short: tuple
    text: tuple
    votes: int
    svotes: int
    lcount: int
    scount: int

    @classmethod
    def make(cls, s, g, which):
        check(s["id"] == g["id"] and which in ("fit", "val", "eval"))
        n = len(g["annotations"]["id"])
        check(n == (5 if which == "eval" else 1))
        marks = tuple(annotation(g["annotations"], i, s["candidates"]) for i in range(n))
        return cls.from_marks(marks, 2 if which == "eval" else 1)

    @classmethod
    def from_marks(cls, marks, minimum):
        # The threshold counts non-null judgements. Positive voters can disagree.
        lq = Counter(v.long for v in marks if v.long is not None)
        sq = Counter(v.short for v in marks if v.short is not None)
        long = tuple(lq) if lq.total() >= minimum else ()
        short = tuple(sq) if sq.total() >= minimum else ()
        return cls(
            tuple(marks),
            long,
            short,
            tuple(u for u in short if isinstance(u, tuple)),
            lq.total(),
            sq.total(),
            max(lq.values(), default=0),
            max(sq.values(), default=0),
        )

    def eligible(self):
        return dict(
            n=1,
            long=int(bool(self.long)),
            short=int(bool(self.short)),
            text=int(bool(self.text)),
            verdict=int(any(isinstance(t, int) for t in self.short)),
            multi=int(bool(self.text) and all(len(x) > 1 for x in self.text)),
            long_disagree=int(len(self.long) > 1),
            short_disagree=int(len(self.short) > 1),
            long_agree=int(bool(self.long) and self.lcount >= 2),
            short_agree=int(bool(self.short) and self.scount >= 2),
            long_one=int(self.votes == 1),
            short_one=int(self.svotes == 1),
        )


def visible(ids, runs):
    if not runs:
        return ()
    intervals = ids.searchsorted(np.asarray(runs, dtype="i"))
    if (intervals[:, 1] <= intervals[:, 0]).any():
        return ()
    return spread(intervals)


def literal(ids, spans):
    """Original half-open token boundaries of visible intervals, excluding partial split tokens."""
    out = []
    for a, b in spans:
        if not (0 <= a < b <= len(ids)):
            raise ValueError("Invalid visible interval")
        if (a and ids[a] == ids[a - 1]) or (b < len(ids) and ids[b - 1] == ids[b]):
            return None
        out.append((int(ids[a]), int(ids[b - 1] + 1)))
    return tuple(sorted(set(out))) if out else None


def length(parts):
    return sum(b - a for a, b in parts)


def visible_gold(truth, ids):
    texts = {k: visible(ids, k) for k in truth.text}
    longs = {k: visible(ids, [k]) for k in truth.long}
    pairs = tuple(
        (texts[u.short], longs[u.long])
        for u in truth.marks
        if u.short in texts and u.long in longs and texts[u.short] and longs[u.long]
    )
    return texts, longs, pairs


def ceilings(truth, ids, guard):
    text, long, pairs = visible_gold(truth, ids)
    out = {}
    for group, options in (
        ("text", text.values()),
        ("long", long.values()),
        ("both", [spread(a + b) for a, b in pairs]),
    ):
        out[group + "_visible"] = int(any(options))
        for mode in ("raw", "cue", "sentence"):

            def price(parts, mode=mode):
                if mode == "raw":
                    return length(parts)
                return length(
                    spread([guard.close(*item, all_sentences=mode == "sentence") for item in parts])
                )

            values = [price(v) for v in options if v]
            for w in WIDTHS:
                out[f"{group}_{mode}_{w}"] = int(any(v <= w for v in values))
    return out


def accepted(address, options):
    made = address is not None
    good = made and address in options
    return (int(bool(options)), int(made), int(good), int(good or (not made and not options)))


def in_view(parts, options):
    return any(v and contains(parts, v) for v in options)


def fraction(parts, ref):
    if not ref:
        return 0.0
    return sum(max(0, min(b, y) - max(a, x)) for a, b in parts for x, y in ref) / length(ref)


def quality(parts, book):
    text, long, pairs = book
    whole = in_view(parts, text.values())
    support = [fraction(parts, v) for v in long.values()]
    together = [fraction(parts, b) for a, b in pairs if contains(parts, a)]
    return dict(
        text=int(whole),
        long=int(1.0 in support),
        fraction=max(support, default=0.0),
        both=int(1.0 in together),
        context=max(together, default=0.0),
    )


def targets(t, cs, ids):
    # All human spans of one answer must fit the same hypothesized parent.
    n = len(cs)
    good = np.zeros(n, bool)
    cover = np.zeros(n, bool)
    for a, b in t.long:
        good |= (cs[:, 0] == a) & (cs[:, 1] == b)
    for unit in t.text:
        if not visible(ids, unit):
            continue
        cover |= (cs[:, 0] <= min(a for a, b in unit)) & (cs[:, 1] >= max(b for a, b in unit))
    return good, cover


def recalled(positions, labels, depths=(1, 4, 8, 16)):
    good = np.r_[labels, False]
    check(positions.ndim == 2 and (positions >= -1).all() and (positions < len(labels)).all())
    return np.maximum.accumulate(good[positions], axis=1)[:, np.asarray(depths) - 1]
