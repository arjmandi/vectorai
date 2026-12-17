"""Post-selection diagnostics. No helper here is called during display selection."""

import re
from collections import Counter

import numpy as np

from .azalea_scope import spread
from .guten import WIDTHS, check

REASONS = ("hit", "absent", "length", "scope", "miss")
CUTS = ("no_core", "core", "probe_only", "offer_only", "both")
LEX = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.U)
CONTRAST = frozenset(
    "but however although though yet except unless despite whereas nevertheless instead".split()
)


def size(runs):
    return sum(b - a for a, b in runs)


def insert_cost(runs, a, b):
    """Cardinality of a union of disjoint runs and one interval."""
    return size(runs) + b - a - sum(max(0, min(b, y) - max(a, x)) for x, y in runs)


def opportunity(guard, spans, path, level, regions):
    """Do not classify an off-list hit as a miss. Multiple occurrences may be legal."""
    cap = WIDTHS[level]
    prior = path[level - 1] if level else ()
    now = path[level]
    nxt = WIDTHS[level + 1] if level < 2 else cap
    ok = [(a, b) for a, b, _ in spans if b - a <= cap]
    legal = [(a, b, u, v) for a, b in ok for u, v in [guard.close(a, b)] if v - u <= cap]
    hit = int(any(any(x <= a and b <= y for x, y in now) for a, b in ok))
    check(not hit or legal)
    reason = (
        "hit"
        if hit
        else "absent"
        if not spans
        else "length"
        if not ok
        else "scope"
        if not legal
        else "miss"
    )
    r = {k: int(reason == k) for k in REASONS}
    r.update(
        dict.fromkeys(
            (
                *CUTS,
                "within5",
                "one",
                "disjoint",
                "partial",
                "keep",
                "append",
                "expand",
                "rescued",
                "late",
                "visible",
                "prior_cost",
                "now_cost",
            ),
            0,
        )
    )
    if reason != "miss":
        return r

    def covered(ids):
        return any(2 * x <= a + b - 1 < 2 * y for a, b, _, _ in legal for x, y in ids)

    core, probe, offer = map(covered, regions)
    check(core or not (probe or offer))
    k = (
        "no_core"
        if not core
        else "both"
        if probe and offer
        else "probe_only"
        if probe
        else "offer_only"
        if offer
        else "core"
    )
    r[k] = 1
    lengths = [(insert_cost(now, a, b) - size(now), b - a) for a, b, _, _ in legal]
    missing = min(d for d, _ in lengths)
    visible = max((n - d) / n for d, n in lengths)
    check(missing >= 1 and 0 <= visible < 1)
    first = min(insert_cost(prior, u, v) for _, _, u, v in legal)
    extra = min(insert_cost(now, u, v) for _, _, u, v in legal)
    check(first <= extra)
    later = [
        any(x <= a and b <= y for x, y in q for a, b, _, _ in legal) for q in path[level + 1 :]
    ]
    r.update(
        within5=int(missing <= 5),
        one=int(missing == 1),
        disjoint=int(visible == 0),
        partial=int(visible > 0),
        keep=int(first <= cap),
        append=int(extra <= cap),
        expand=int(level < 2 and extra <= nxt),
        rescued=int(any(later[:1])),
        late=int(any(later)),
        visible=visible,
        prior_cost=first,
        now_cost=extra,
    )
    return r


def parts(guard, runs, contrast):
    """Count cue losses and their denominators. A marker is lost only if its word is missing."""
    total = Counter()
    for a, b in runs:
        for i in range(guard.sentence[a], guard.sentence[b - 1] + 1):
            total[i] += min(b, int(guard.bounds[i + 1])) - max(a, int(guard.bounds[i]))
    losses = lost = broken = adverse = fragments = protected = 0
    for i, n in total.items():
        a, b = guard.bounds[i : i + 2]
        protected += int(guard.blocked[i])
        if n == b - a:
            continue
        fragments += 1
        adverse += int(contrast[i])
        if not guard.blocked[i]:
            continue
        broken += 1
        omitted = sum(
            1 for j in (np.flatnonzero(guard.cue[a:b]) + a) if not any(x <= j < y for x, y in runs)
        )
        losses += omitted
        lost += int(omitted > 0)
    return dict(
        sentences=len(total),
        protected=protected,
        fractures=fragments,
        contrast=adverse,
        broken=broken,
        lost=lost,
        losses=losses,
        affected=int(lost > 0),
    )


def tokens(s):
    return Counter(LEX.findall(s.lower()))


def coverage(want, got):
    return sum((want & got).values()) / max(1, sum(want.values()))


def overlap(shelf, runs, answer, source):
    pieces = [t.lower() for a, b in runs for *_, t in shelf.window(a, b)]
    literal = answer.lower()
    got = Counter()
    for z in pieces:
        got.update(tokens(z))
    want = tokens(literal)
    visible = coverage(want, got)
    ceiling = coverage(want, source)
    check(visible <= ceiling)
    return dict(
        complete=int(bool(literal.strip()) and any(literal in p for p in pieces)),
        recall=visible,
        all_tokens=int(visible == 1),
        max_recall=ceiling,
    )


def synthetic():
    # The reader is stipulated to nominate the indicated phrase. Test the scope constraint.
    from .azalea_scope import Guard

    samples = (
        ("explicit", "The team did not deliver the parcel.", 4, 7, 48),
        ("contracted", "The team couldn’t deliver the parcel.", 3, 6, 48),
        ("split", "The team did not deliver the parcel.", 4, 7, 48),
        ("impossible", "The team did not " + "always " * 55 + "deliver the parcel.", 59, 62, 48),
        ("contrast", "Those drivers volunteered but never drove.", 1, 3, 48),
        ("later", "They delivered the parcel. That claim was false.", 0, 4, 48),
        (
            "implicit",
            "The announcement that they delivered the parcel was a fabrication.",
            4,
            7,
            48,
        ),
    )
    for k, s, a, b, cap in samples:
        w = s.split()
        guard = Guard.make(w)
        check(0 <= a < b <= len(w))
        if k == "split":
            from .guten import Shelf

            split = Shelf.build([" ".join(w[:4]), " ".join(w[4:])])
            guard = Guard.from_shelf(split)
        u, v = guard.close(a, b)
        safe = spread([(u, v)] if v - u <= cap else ())
        outcome = guard.inspect(safe)
        check(outcome["broken"] == 0 and outcome["words"] <= cap)
        yield dict(
            example=k,
            words=len(w),
            target=b - a,
            charge=v - u,
            delivered=outcome["words"],
            before=int(guard.cue[a:b].sum()),
            after=outcome["markers"],
            suppressed=int(not safe),
            unresolved=int(k in ("later", "implicit")),
        )
