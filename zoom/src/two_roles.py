"""Training-derived roles for the two links in short comparison and bridge questions."""

import hashlib

from .two_titles import normalized

ROLES = (
    "misc",
    "director",
    "performer",
    "writer",
    "music",
    "publisher",
    "parent_m",
    "parent_f",
    "partner",
    "child",
    "sibling",
    "born_place",
    "born_time",
    "death_place",
    "death_time",
    "death_cause",
    "country",
    "location",
    "kin",
    "age",
    "release",
    "produced",
    "job",
    "title",
    "founded",
    "other_link",
    "film_country",
    "comparison",
    "award",
    "education",
    "burial",
    "founder",
)


def template(question, titles):
    q = normalized(question)
    for name in sorted(set(titles), key=lambda t: (-len(t), t)):
        term = normalized(name)
        if term.strip() and term in q:
            q = q.replace(term, " @ ")
    return q


def linked(q):
    if "director" in q:
        if "more director" in q:
            return ("director", "director")
        first = "director"
    elif "performer" in q:
        first = "performer"
    elif "composer" in q or "music" in q:
        first = "music"
    elif "published" in q or "publisher" in q:
        first = "publisher"
    elif "author" in q or "writ" in q:
        first = "writer"
    elif "produc" in q:
        first = "produced"
    elif "founder" in q:
        first = "founder"
    elif "maternal" in q:
        first = "parent_f"
    elif "paternal" in q:
        first = "parent_m"
    elif "uncle" in q or "aunt" in q:
        return ("kin", "sibling")
    elif "grand" in q:
        first = "child" if "grandchild" in q or "grandson" in q or "granddaughter" in q else "kin"
    elif "father" in q:
        first = "parent_m"
    elif "mother" in q:
        first = "parent_f"
    elif "wife" in q or "husband" in q:
        first = "partner"
    elif "son " in q or "daughter " in q:
        first = "child"
    else:
        first = None
    place = "place" in q or "where" in q
    if "award" in q or "prize" in q:
        last = "award"
    elif "study" in q or "alma mater" in q or "graduat" in q or "educated" in q:
        last = "education"
    elif "burial" in q or "buried" in q:
        last = "burial"
    elif "cause" in q or "why" in q:
        last = "death_cause"
    elif "died" in q or " die " in q or "death" in q or "passed away" in q:
        last = "death_place" if place else "death_time"
    elif "lived longer" in q:
        last = "age"
    elif "born" in q or "birth" in q or "older" in q or "younger" in q:
        last = "born_place" if place else "born_time"
    elif "located" in q:
        last = "location"
    elif "country" in q or "national" in q or "citizen" in q or " from " in q:
        last = "film_country" if first is None and ("film" in q or "movie" in q) else "country"
    elif "spouse" in q or "wife" in q or "husband" in q:
        last = "partner"
    elif "father" in q:
        last = "parent_m"
    elif "mother" in q:
        last = "parent_f"
    elif "child" in q or "grandson" in q or "daughter" in q:
        last = "child"
    elif "founded" in q or "establish" in q:
        last = "founded"
    elif "release" in q or "came out" in q:
        last = "release"
    elif "profession" in q or "occupation" in q:
        last = "job"
    elif "same" in q or "both" in q or " or " in q:
        last = "comparison"
    else:
        last = "misc"
    return first, last


def assign(question, names):
    q = template(question, names)
    first, second = linked(q)
    result = []
    names = [normalized(t) for t in names]
    query = normalized(question)
    for t in names:
        direct = (
            t.strip()
            and t in query
            and not any(t != other and t in other and other in query for other in names)
        )
        use = first if direct and first is not None else second
        result.append(ROLES.index(use))
    return result


def source_key(t, sentences):
    h = hashlib.sha256()
    for line in (t, *sentences):
        x = line.encode()
        h.update(len(x).to_bytes(4, "big"))
        h.update(x)
    return h.hexdigest()
