"""A short route that can answer without constructing a ten-article feature matrix."""

from dataclasses import dataclass

from .two_linear import cues
from .two_roles import source_key
from .two_titles import article, collapse, normalized, title


def roots(query, words, names):
    # Prefer the literal title, including punctuation, over a shorter normalized alias.
    raw = query.lower()
    full = [i for i, t in enumerate(names) if t.key and t.full in words]
    if not full:
        return ()
    result = []
    for i in full:
        t = names[i]
        if any(
            t.full in names[j].full
            and (
                len(t.full) < len(names[j].full)
                or (names[j].raw in raw and t.raw not in raw)
                or (t.raw in names[j].raw and names[j].raw in raw)
            )
            for j in full
            if i != j
        ):
            continue
        result.append(i)
    return tuple(result)


def destination(text, names, remaining):
    matches = [
        j
        for j in remaining
        if names[j].alias and names[j].main in text and len(names[j].alias) >= 3
    ]
    return matches[0] if len(matches) == 1 else None


def resolve(query, titles, texts):
    words = normalized(query)
    names = [title(t) for t in titles]
    ids = roots(query, words, names)
    if len(ids) not in (1, 2):
        return ()
    mask = words
    for i in ids:
        mask = mask.replace(names[i].full, " @ ")
    double = (
        ("director" in mask or "producer" in mask)
        and " more " not in mask
        and " same director" not in mask
        and " same producer" not in mask
    )
    if len(ids) == 2 and not double:
        return ids
    rest = [j for j in range(len(names)) if j not in ids]
    to = tuple(destination(article(texts[i]).text, names, rest) for i in ids)
    if None in to or len(set(to)) != len(to):
        return ()
    return tuple(sorted(ids + to))


def unanimous(entries, t, lines, role):
    a = entries.get(source_key(t, lines), {}).get(str(role))
    if a is None:
        return ()
    if len(a) != len(lines) + 1:
        raise ValueError("Check ordinal count")
    result = tuple(j for j, v in enumerate(a[1:]) if v)
    if all(a[j + 1] == a[0] for j in result):
        return result
    return ()


@dataclass(frozen=True)
class Shortcut:
    support: frozenset
    margin: float
    quantities: tuple
    scored: int
    seen: int


def choose(q, names, texts, learner, entries):
    support = set()
    strength = float("inf")
    lookups = 0
    inputs = 0
    quantities = []
    for t, lines, cue in zip(names, texts, cues(q, names), strict=True):
        if not lines:
            raise ValueError("The chosen source contains no sentences")
        if len(lines) == 1:
            selected = (0,)
        else:
            selected = unanimous(entries, t, lines, cue[0]) if entries is not None else ()
            if selected:
                lookups += 1
            else:
                values = learner.values(lines, cue)
                order = sorted(range(len(lines)), key=values.__getitem__, reverse=True)
                margin = values[order[0]] - values[order[1]]
                strength = min(strength, margin)
                inputs += len(lines)
                quantities.append((cue[0], len(lines), order[0], float(margin)))
                selected = (order[0],)
        support.update((t, j) for j in selected)
    return Shortcut(frozenset(support), strength, tuple(quantities), inputs, lookups)


def short(q, learner, entries):
    titles, docs = collapse(q)
    ids = resolve(q.question, titles, docs)
    if not ids:
        return None
    return choose(q.question, [titles[i] for i in ids], [docs[i] for i in ids], learner, entries)
