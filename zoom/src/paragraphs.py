"""Conservative source boundaries for lists in a normalized scientific manuscript."""

import re

from .segmentation import W

BULLET = r"(?:[•●▪◦‣]|\([ivx]{1,4}\)|\([1-9]\)|[1-9]\))"
BREAK = re.compile(r"[.!?](?=\s+(?:[\"“(\[A-Z0-9]|" + BULLET + r"))|[.!?]$")
# Only remove a *complete, generic* list heading. Scope conditions stay with the
# item even when the heading is long enough to make it an ineligible sentence.
INTRO = re.compile(
    r"(?i)^(?:in (?:summary|brief|conclusion|this (?:paper|work)),?\s+)?"
    r"(?:(?:our|the|we make(?: the)?)\s+)?(?:(?:main|key|following|two|three|four|major)\s+){0,3}"
    r"(?:contributions?|key results|main findings)"
    r"(?:\s+(?:of (?:this|our) (?:work|paper)|are|can be|are as|include|as|follows|summari[zs]ed|listed)){0,6}"
    r"\s*:\s*(?=" + BULLET + r")"
)
START = re.compile(r"^" + BULLET + r"\s*")
ENUM = re.compile(r"(?<!\S)" + BULLET + r"\s+")


def blocks(body):
    """Emit disjoint source intervals ending in sentence punctuation."""
    lo = 0
    for hit in BREAK.finditer(body):
        hi = hit.end()
        while lo < hi and body[lo].isspace():
            lo += 1
        raw = body[lo:hi]
        prior = lo
        lo = hi
        header = INTRO.match(raw)
        if header:
            prior += header.end()
            raw = raw[header.end() :]
        n = len(raw.split())
        if (
            not (5 <= n <= 65)
            or sum(c.isalpha() for c in raw) < 0.56 * len(raw)
            or len(W.findall(raw.lower())) < 5
        ):
            continue
        if not raw or raw[-1] not in "?!." or body[prior:hi] != raw:
            raise ValueError("Invalid source interval")
        yield raw, prior
