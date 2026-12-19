"""Inspect a diagnostic tenth of the questions with article names removed. No answers."""

import hashlib
from collections import Counter

from src.alter import records
from src.follow_query import SLOT, anchors, normalized


def sample(question):
    h = hashlib.sha256(("intent-1/" + question).encode()).hexdigest()
    return int(h, 16) % 10 == 0


def mask(row):
    q, _ = anchors(row["question"], {t for t, _ in row["context"]})
    return normalized(q).replace(SLOT, "@").strip()


def inspect():
    from .follow_run import stream

    flags = (a[-1] for a in stream("adver", "flow"))
    edited = ({"question": r["question"], "context": r["context"]} for r in records("adver"))
    original = ({"question": r["question"], "context": r["context"]} for r in records("clean"))
    forms = Counter()
    paired = Counter()
    for before, after, f in zip(original, edited, flags, strict=True):
        if not sample(after["question"]):
            continue
        x, y = mask(before), mask(after)
        if not (f["compare"] or f["leaf"]):
            forms[(f["path"], y)] += 1
        paired[(x, y)] += 1
    print(sum(paired.values()), len(paired), sum(forms.values()), len(forms))
    for (path, form), n in forms.most_common(90):
        if n > 1:
            print(n, path, form)
    x = Counter()
    for (old, _new), n in paired.items():
        if old.count("@") > 1:
            x[old] += n
    for old, n in x.most_common(45):
        if n > 1:
            print(n, "previous", old)


if __name__ == "__main__":
    inspect()
