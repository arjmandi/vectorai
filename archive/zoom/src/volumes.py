"""Recover a complete chapter-independent search space from Gutenberg UTF-8 editions."""

import re
from collections import defaultdict

START = re.compile(r"^\*{3} *(?:START) OF (?:THE|THIS) PROJECT GUTENBERG[^\r\n]*", re.I | re.M)
END = re.compile(r"^\*{3} *(?:END) OF (?:THE|THIS) PROJECT GUTENBERG[^\r\n]*", re.I | re.M)
BLANK = re.compile(r"\r?\n[^\S\r\n]*(?:\r?\n[^\S\r\n]*)+")
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def paragraphs(s):
    """Unicode code point offsets in the decoded file, including its original newline styles."""
    start = list(START.finditer(s))
    end = list(END.finditer(s))
    if len(start) != 1 or len(end) != 1 or start[0].end() >= end[0].start():
        raise ValueError("Invalid book envelope")
    a, b = start[0].end(), end[0].start()
    intervals = [(m.start(), m.end()) for m in BLANK.finditer(s, a, b)]
    for right, following in [*intervals, (b, b)]:
        raw = s[a:right]
        if raw.strip():
            lo, hi = a + len(raw) - len(raw.lstrip()), a + len(raw.rstrip())
            yield lo, hi, " ".join(s[lo:hi].split())
        a = following


def normalize(s):
    return " ".join(WORD.findall(s.casefold()))


def alignment(docs, marked):
    """Only for evaluation. All possible addresses for each complete paragraph."""
    exact, words = defaultdict(list), defaultdict(list)
    for i, p in enumerate(docs):
        exact[" ".join(p.split())].append(i)
        if phrase := normalize(p):
            words[phrase].append(i)
    strict = [exact.get(" ".join(s.split()), []) for s in marked]
    matched = [a or words.get(normalize(s), []) for s, a in zip(marked, strict, strict=True)]
    return strict, matched


def evaluate(orders, mapping, targets, n):
    """Full support-set recall with multiple valid addresses. Never drop unaligned requests here."""
    if len(orders) != len(targets) or n <= 0:
        raise ValueError("Bad evidence evaluation")
    for row, y in zip(orders, targets, strict=True):
        if not y:
            raise ValueError("No targets")
        positions = set(row[:n])
        unique = list(dict.fromkeys(y))
        hits = sum(bool(positions.intersection(mapping[j])) for j in unique)
        aligned = all(mapping[j] for j in unique)
        yield bool(aligned), bool(hits == len(unique)), hits / len(unique), bool(hits)


def positions(docs, offsets, q):
    """Return original character ranges for a membership set in the source order."""
    if len(offsets) != len(docs) or any(i < 0 or i >= len(docs) for i in q):
        raise ValueError("Bad source coordinates")
    return [offsets[i] for i in sorted(set(q))]
