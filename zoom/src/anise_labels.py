"""Grade human references only after all choices have been serialized."""

from time import perf_counter as clock

import numpy as np

from .anise import KEEP, OPTIONS, POSITION, properties
from .caraway import normalized
from .caraway_labels import visible_gold
from .caraway_scope import Scope
from .chervil_field import addresses
from .chervil_labels import tags
from .fennel import INDEX
from .fennel_labels import coverage, decisions, screen
from .guten import check


def pointers(z, e, d, t):
    # Reuse the identical proposed answers that were issued before placement.
    row = INDEX[POSITION]
    long, short = zip(*addresses(e, d), strict=True)

    def receive(unit):
        ids = {}
        for i, k in enumerate(row):
            if unit[k]:
                ids.setdefault(unit[k], []).append(i)
        out = np.zeros(z.shape[:2], bool)
        for v, ix in ids.items():
            out[ix] = coverage(z[ix], v)
        return out

    def mask(items):
        return np.asarray(items, bool)[row, None]

    literal = receive([e.unit[k] if k >= 0 else () for k in d[:, 1]])
    visible = receive(
        [
            ((int(e.src[i, 1]), int(e.src[i, 2])),) if i >= 0 and e.src[i, 1] < e.src[i, 2] else ()
            for i in d[:, 0]
        ]
    )
    response = visible & mask([isinstance(s, int) for s in short])
    given = literal | response
    correct = given & mask([s in t.short for s in short])
    located = visible & mask([p in t.long for p in long])
    match = mask(
        [
            any(a.long == p and a.short == s for a in t.marks)
            for p, s in zip(long, short, strict=True)
        ]
    )
    return dict(
        given=given,
        correct=correct,
        alarm=given & (not t.short),
        literal=literal,
        exact=literal & correct,
        verdict=response,
        right=response & correct,
        pair=match & located & correct,
        offered=visible,
        located=located,
    )


def gather(which, stream, views, prev, issued):
    started = clock()
    overlap = [
        i for i, (c, p) in enumerate(OPTIONS) if c.limits == "three" and p in ("forward", "free")
    ]
    origin = [POSITION[i] + int(OPTIONS[i][1] == "free") for i in overlap]
    for j, (e, z, y, d, row) in enumerate(
        zip(stream, views, prev, issued, tags(which), strict=True)
    ):
        s, k, label, seen, t = row
        check((e.shard, e.j, normalized(e.title)) == (s, k, label))
        g = properties(z, Scope.make(e.bits, "wide"), Scope.make(e.bits, "cue"), e.ids)
        book = visible_gold(t, e.ids)
        g.update(screen(z, book))
        g.update(pointers(z, e, d, t))
        old = screen(y, book)
        old.update(decisions(y, e, d, t))
        for key in (
            "text",
            "long",
            "both",
            "context",
            "fraction",
            "given",
            "correct",
            "exact",
            "pair",
            "located",
        ):
            check(
                (g[key][KEEP, 1:] >= g[key][KEEP, :-1]).all()
                and np.array_equal(g[key][overlap], old[key][origin]),
                key,
            )
        for key, v in (
            ("text_gold", bool(t.text)),
            ("long_gold", bool(t.long)),
            ("short_gold", bool(t.short)),
            ("n", True),
        ):
            g[key] = np.full(z.shape[:2], v, "i")
        yield label, seen, g, {"text": old["text"]}
        if (j + 1) % 500 == 0:
            print(which, j + 1, round(clock() - started, 3), flush=True)
