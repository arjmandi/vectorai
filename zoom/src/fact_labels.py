"""Training supervision for a reusable relation reader. Never used on an unlabelled question."""

import re
from collections import defaultdict
from functools import lru_cache

from .two_titles import PARENS, normalized


@lru_cache(maxsize=131072)
def bare(title):
    return normalized(PARENS.sub("", title))


def mask_question(query, names):
    # Lowercasing can change the number of characters. Keep indices in the lowered string.
    q = query.lower()
    found = []
    for t in sorted(set(names), key=lambda x: (-len(x), x)):
        k = t.lower()
        if not k or k not in q:
            continue
        i = q.index(k)
        q = q[:i] + " \x01 " + q[i + len(k) :]
        found.append(t)
    return " ".join(q.split()), tuple(sorted(found))


def title_score(name, entity):
    if name.lower().strip() == entity.lower().strip():
        return 9
    a, b = normalized(name), normalized(entity)
    if a == b:
        return 8
    if bare(name) == bare(entity):
        return 7
    if not b.strip():
        return 0
    if a in b or b in a:
        return 5
    x, y = set(a.split()), set(b.split())
    if not x or not y:
        return 0
    return 4 * len(x & y) / max(len(x), len(y))


def locate(lines, marked, value):
    """Observe character positions only through actual labeled lines in training."""
    if not value.strip():
        return ()
    out = []
    for j in sorted(marked):
        if not 0 <= j < len(lines):
            continue
        text = lines[j]
        if value.lower() not in text.lower():
            continue
        for match in re.finditer(re.escape(value), text, flags=re.IGNORECASE):
            start, end = match.span()
            clean = int(
                (start == 0 or not text[start - 1].isalnum())
                and (end == len(text) or not text[end].isalnum())
            )
            out.append((clean, int(text[start:end] == value), j, start, end))
    if not out:
        return ()
    best = max(item[:2] for item in out)
    return tuple((j, x, y) for a, b, j, x, y in out if (a, b) == best)


def match_triples(table, key, triples):
    """When tied, label no source. Keep all equally spelled occurrences within a source."""
    labels = defaultdict(set)
    skipped = 0
    ambiguous = 0
    addresses = defaultdict(set)
    for t, j in key:
        if t in table:
            addresses[t].add(j)
    for subject, relation, value in triples:
        candidates = []
        for t in sorted(addresses):
            spans = locate(table[t], addresses[t], value)
            if spans:
                candidates.append((title_score(t, subject), t, spans))
        if not candidates:
            skipped += 1
            continue
        candidates.sort(reverse=True)
        s, t, spans = candidates[0]
        if len(candidates) >= 2 and candidates[1][0] == s:
            ambiguous += 1
            continue
        labels[t, relation].update(spans)
    return {k: tuple(sorted(v)) for k, v in sorted(labels.items())}, skipped, ambiguous
