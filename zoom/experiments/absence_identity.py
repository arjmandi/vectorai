"""Audit overlaps, missing endpoints and ambiguity separately from predictive performance."""

import csv
import sys
from collections import Counter

import numpy as np

from src.absence import clean, truth
from src.absence_basis import pattern
from src.absence_work import distinct, fingerprint, request
from src.data import RESULTS
from src.fact_codec import tokenizer

from .absence_data import entries
from .common import write


class Seen:
    def __init__(self):
        self.subject = set()
        self.sentence = set()
        self.pair = set()

    def add(self, title, sentence):
        a, b = clean(title), clean(sentence)
        self.subject.add(a)
        self.sentence.add(b)
        self.pair.add((a, b))

    def lookup(self, item):
        a, b = clean(item.title), clean(item.text)
        return a in self.subject, b in self.sentence, (a, b) in self.pair

    def overlaps(self, group, examples, comparison):
        overlap = np.asarray(list(map(self.lookup, examples)))
        return dict(
            group=group,
            comparison=comparison,
            n=len(examples),
            subjects=len(self.subject),
            sentences=len(self.sentence),
            pairs=len(self.pair),
            subject=int(overlap[:, 0].sum()),
            sentence=int(overlap[:, 1].sum()),
            pair=int(overlap[:, 2].sum()),
            either=int(overlap.any(1).sum()),
            new=int((~overlap.any(1)).sum()),
        )


def training(fold, splits):
    lookup = Seen()
    for part in splits:
        for x in entries(fold, part):
            lookup.add(x.title, x.text)
    return lookup


def census(fold, rows):
    known = fold == "closed"
    values = {}
    conflicts = changed = 0
    divergent = set()
    for item in rows:
        key = request(item, known)
        earlier = values.setdefault(key, item.answers)
        conflicts += int(earlier != item.answers)
        if truth(earlier) != truth(item.answers):
            changed += 1
            divergent.add(key)
    counts = Counter(request(t, known) for t in rows)
    return dict(
        fold=fold,
        n=len(rows),
        questions=len({x.request().question for x in rows}),
        requests=len(values),
        repeated=sum(v > 1 for v in counts.values()),
        highest=max(counts.values()),
        conflict=conflicts,
        conflicting_words=changed,
        disputed_requests=len(divergent),
        properties=len({t.relation for t in rows}),
        patterns=len({pattern(x.request()) for x in rows}),
        subjects=len({t.title for t in rows}),
        sentences=len({x.text for x in rows}),
        sources=len({(x.title, x.text) for x in rows}),
        pairs=len({x.coordinate() for x in rows}),
    )


def audit():
    from .fact_data import article_records

    checks = []
    overlap = []
    subsets = []
    global_rows = []
    for mode in [*range(10), "closed"]:
        data = list(entries(mode, "test"))
        if mode != "closed":
            global_rows.extend(data)
        counts = census(mode, data)
        checks.append(counts)
        for group in (("fit",), ("fit", "check"), ("select" if mode == "closed" else "dev",)):
            t = training(mode, group)
            summary = t.overlaps(mode, data, "+".join(group))
            if mode == "closed" and summary["either"]:
                raise ArithmeticError("Known-role training contamination")
            overlap.append(summary)
        if mode in (0, "closed"):
            indices, questions = distinct(data, known=mode == "closed")
            subsets.append(
                dict(
                    **census(mode, [data[i] for i in indices]),
                    sha256=fingerprint(questions),
                )
            )
    checks.append(census("union", global_rows))
    for group in ("fit", "stack", "probe", "control"):
        other = Seen()
        for _, name, lines, _ in article_records(group):
            for line in lines:
                other.add(name, line)
        overlap.append(other.overlaps("closed", data, "2wiki_" + group))
    write("absence_identity", checks)
    write("absence_distinct", subsets)
    write("absence_overlap", overlap)
    print("Occurrences", sum(r["n"] for r in checks[:10]))
    print("Distinct within folds", sum(r["requests"] for r in checks[:10]))
    print("Distinct overall", checks[-1]["requests"])
    print("Workload", subsets, flush=True)


def stat(path):
    with (RESULTS / path).open() as f:
        (x,) = list(csv.DictReader(f))
        return x


def caps():
    result = []
    tok = tokenizer()
    for mode in [*range(10), "closed"]:
        for name in (("select" if mode == "closed" else "dev"), "test"):
            data = list(entries(mode, name))
            for panel in ("closed",) if mode == "closed" else ("joint", "base"):
                c = stat(f"absence_{mode}_{name}_{panel}_build.csv")
                prefix = [x.request().question if panel == "joint" else x.title for x in data]
                lost = sum(
                    len(y.ids) > 40 for y in tok.encode_batch(prefix, add_special_tokens=False)
                )
                result.append(
                    dict(
                        fold=mode,
                        split=name,
                        rule=panel,
                        n=len(data),
                        prefix_clipped=lost,
                        missing_tail=int(c["beyond"]),
                        empty=int(c["source_empty"]),
                    )
                )
            r = stat(f"absence_{mode}_{name}_roberta_emit.csv")
            result.append(
                dict(
                    fold=mode,
                    split=name,
                    rule="roberta",
                    n=len(data),
                    prefix_clipped=0,
                    missing_tail=int(r["capped"]),
                    empty="",
                )
            )
    write("absence_caps", result)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"caps": caps, "audit": audit}[job]()
