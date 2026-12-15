"""Measure role recognition independently of article and sentence decisions on training data."""

import sys
from collections import Counter

import orjson

from src.fact_labels import mask_question, match_triples
from src.fact_queries import Forms
from src.two_scoring import surface
from src.twowiki import separated

from .common import write
from .fact_data import WORK
from .two_titles import december, selected


def forms():
    return Forms(orjson.loads((WORK / "fit-patterns.json").read_bytes()))


def measure(split):
    if split not in ("probe", "stack", "control"):
        raise ValueError(split)
    mapper = forms()
    counts = Counter()
    channels = Counter()
    matches = Counter()
    misses = Counter()
    for example in december("train"):
        q, key = separated(example)
        if not selected(q, split):
            continue
        table = surface(q)
        names = sorted({t for t, j in key})
        _, anchors = mask_question(q.question, names)
        frame = mapper.match(q.question, table)
        labels, _, _ = match_triples(table, key, example["evidences"])
        pred = frame.channels(q.question, names)
        target = {t for t, r in labels}
        errors = 0
        for t, r in zip(names, pred, strict=True):
            if t not in target:
                continue
            channels[r] += 1
            if (t, r) in labels:
                matches[r] += 1
            else:
                errors += 1
                misses[(r, next(actual for h, actual in labels if h == t))] += 1
        counts.update(
            questions=1,
            recognized=int(frame.count > 0),
            anchors=int(anchors == frame.named),
            count=int(len(names) == frame.count),
            ambiguous=int(frame.collisions > 0),
            covered=len(target),
            fields=len(names),
            labeled=int(len(target) == len(names)),
            wrong=errors,
            exact=int(not errors and len(target) == len(names)),
        )
    print(split, counts, misses.most_common(5), flush=True)
    write(f"fact_{split}_parse", [dict(split=split, **counts)])
    write(
        f"fact_{split}_channels",
        [dict(role=r, n=n, correct=matches[r]) for r, n in channels.most_common()],
    )


if __name__ == "__main__":
    for split in sys.argv[1:]:
        measure(split)
