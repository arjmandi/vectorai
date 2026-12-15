"""Each eligible source sentence is encoded once per subject, for every named property."""

from dataclasses import dataclass

import numpy as np

from .edge_data import codes, meanings, row


def supported():
    from .absence_archive import ROLES
    from .fact_codec import RELATIONS

    names = meanings()
    shared = {
        index: RELATIONS.index(names[key])
        for index, key in enumerate(codes())
        if names[key] in ROLES
    }
    if len(shared) != 21 or len(set(shared.values())) != len(shared):
        raise ValueError("Check ontology mapping")
    return shared


@dataclass(frozen=True)
class Source:
    subject: str
    sentence: str
    objects: tuple
    article: int
    position: int
    cluster: int


def sentences(doc, article, ptr):
    """The object key counts pairs across the collection. All spans half-open in code points."""
    n = len(doc.entities)
    for position, words in enumerate(doc.lines):
        text = " ".join(words)
        groups = {}
        offsets = np.r_[0, np.cumsum([len(x) + 1 for x in words])]
        for k, group in enumerate(doc.entities):
            for m in group:
                if m.sentence == position:
                    s, e = int(offsets[m.start]), int(offsets[m.stop]) - 1
                    if not text[s:e] == doc.literal(m):
                        raise ArithmeticError("Lost target coordinates")
                    groups.setdefault(k, set()).add((s, e))
        for h, possible in groups.items():
            a, b = min(possible)
            objects = tuple(
                sorted(
                    (ptr + row(h, t, n), s, e)
                    for t, mentions in groups.items()
                    if h != t
                    for s, e in mentions
                )
            )
            yield Source(text[a:b], text, objects, article, position, h)


def aligned(source, record):
    left = {int(x): i for i, x in enumerate(record.left) if record.right[i] > x}
    right = {int(x): i for i, x in enumerate(record.right) if x > record.left[i]}
    return tuple(
        (pair, left[a], right[b])
        for pair, a, b in source.objects
        if a in left and b in right and left[a] <= right[b]
    )


def combine(data, key, value):
    if not np.isfinite(value):
        raise ValueError("Missing or infinite margin")
    data[key] = max(data.get(key, -np.inf), value)


def readout(source, record, fields, links, best, channels, target, every, parts):
    """For the original writer, the best available single is the fallback to an empty set."""
    from .absence_field import unfold

    locations = aligned(source, record)
    choices = {}
    for pair, i, j in locations:
        a, b = int(record.left[i]), int(record.right[j])
        choices.setdefault((a, b), []).append(pair)
        for k, role in enumerate(channels):
            margin = float(fields[k, i, 0]) + float(fields[k, j, 1])
            combine(every, int(96 * pair + role), margin)
    for k, role in enumerate(channels):
        x, y = int(best[k, 0]), int(best[k, 1])
        if x < 0:
            continue
        spans = unfold(links[k]) or ((x, y),)
        margin = float(best[k, 2])
        for i, j in spans:
            a = int(record.left[i])
            b = int(record.right[j])
            if not (0 <= a < b <= len(source.sentence)):
                raise ArithmeticError("Untraceable quotation")
            found = choices.get((a, b), ())
            for pair in found:
                combine(target, int(96 * pair + role), margin)
            parts.append((margin, int(bool(found)), len(found)))


def ordered(values):
    keys = sorted(values)
    return np.asarray(keys, dtype="l"), np.asarray([values[k] for k in keys], "d")
