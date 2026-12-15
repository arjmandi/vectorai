"""Inspect only the public text/IDs for split overlap before scoring MultiSpanQA."""

from collections import Counter

from src.enumeration import fingerprint, records
from src.membership import atoms

from .common import write
from .enumeration_fetch import verify


def signature(x):
    return fingerprint(x.question), fingerprint(x.words)


def summaries(data):
    q = Counter()
    c = Counter()
    both = Counter()
    keys = set()
    for r in data:
        if r.tags:
            raise ValueError("This audit cannot see a label")
        a, b = signature(r.x)
        q[a] += 1
        c[b] += 1
        both[a, b] += 1
        keys.add(r.key)
    return q, c, both, keys


def main():
    for key in ("MultiSpanQA_data.zip", "MultiSpanQA_expand_data.zip"):
        verify(key)
    parts = ("fit", "reserve", "expanded", "multi")
    data = {}
    for split in ("fit", "reserve"):
        data[split] = summaries(
            x for x in records("train", labeled=False) if x.x.held == (split == "reserve")
        )
    for split in ("expanded", "multi"):
        data[split] = summaries(records("valid", expanded=split == "expanded", labeled=False))
    result = []
    for name in parts:
        q, c, both, ids = data[name]
        for other in parts:
            u, v, pairs, keys = data[other]
            result.append(
                dict(
                    panel=name,
                    reference=other,
                    n=len(ids),
                    questions=len(q),
                    passages=len(c),
                    largest=max(c.values()),
                    distinct=len(both),
                    ids=len(ids & keys),
                    q_overlap=sum(q[x] for x in q if x in u),
                    passage_overlap=sum(c[x] for x in c if x in v),
                    both_overlap=sum(both[x] for x in both if x in pairs),
                )
            )
    write("enumeration_overlap", result)
    for r in result:
        if r["panel"] in ("expanded", "multi"):
            print(*r.values())
    sizes = []
    for split in ("train", "valid"):
        for expanded in (False, True):
            raw = pieces = empty = multi = min_words = longest = 0
            for r in records(split, expanded=expanded, labeled=False):
                n = len(r.x.words)
                longest = max(longest, n)
                min_words = min(min_words or n, n)
                raw += n
                for token in r.x.words:
                    k = len(atoms(token))
                    pieces += k
                    empty += k == 0
                    multi += k > 1
            sizes.append(
                dict(
                    split=split,
                    expanded=expanded,
                    shortest=min_words,
                    longest=longest,
                    words=raw,
                    empty=empty,
                    split_words=multi,
                    terms=pieces,
                )
            )
    write("enumeration_lengths", sizes)
    print(sizes)


if __name__ == "__main__":
    main()
