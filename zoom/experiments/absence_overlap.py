"""A deterministic ceiling and a change of weights without changing any fitted model."""

import sys
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

from src.absence import measure, truth
from src.absence_work import request
from src.data import RESULTS

from .absence_data import entries
from .common import write


def ceiling(rows, known=False):
    if not rows:
        raise ValueError("Empty split")
    dist = defaultdict(Counter)
    for x in rows:
        dist[request(x, known)][frozenset(truth(x.answers))] += 1
    right = real = 0
    nonempty = []
    combinations = {}
    for key, counts in dist.items():
        right += max(counts.values())
        real += counts.total() - counts[frozenset()]
        best = max((n for y, n in counts.items() if y), default=0)
        if best:
            nonempty.append((Fraction(best, counts.total()), best, counts.total()))
        combinations[key] = len(counts)
    best = tp = guesses = hits = sent = 0
    for _, n, cost in sorted(nonempty, reverse=True):
        hits += n
        sent += cost
        score = Fraction(2 * hits, real + sent)
        if score > best:
            best, tp, guesses = score, hits, sent
    return dict(
        n=len(rows),
        requests=len(dist),
        different=sum(v > 1 for v in combinations.values()),
        max_em=right / len(rows),
        forced_errors=len(rows) - right,
        max_f1=float(best),
        max_tp=tp,
        positive=real,
        sent=guesses,
    )


def upper():
    total = []
    outputs = []
    for mode in range(10):
        rows = list(entries(mode, "test"))
        total.extend(rows)
        outputs.append(dict(fold=mode, **ceiling(rows)))
    outputs.append(dict(fold="union", **ceiling(total)))
    outputs.append(dict(fold="closed", **ceiling(list(entries("closed", "test")), True)))
    write("absence_ceiling", outputs)
    for r in outputs[-2:]:
        print(r, flush=True)


def classes(examples, seen):
    mask = np.array([seen.lookup(e) for e in examples], bool)
    return {
        "new": ~mask.any(1),
        "familiar": mask.any(1),
        "familiar_source": mask[:, 2],
        "new_source": ~mask[:, 2],
        "familiar_subject": mask[:, 0],
        "new_subject": ~mask[:, 0],
    }


def weighted(examples, known=False):
    counts = Counter(request(e, known) for e in examples)
    seen = set()
    first = []
    weights = []
    for e in examples:
        r = request(e, known)
        weights.append(1.0 / counts[r])
        first.append(r not in seen)
        seen.add(r)
    return {"each": np.array(weights), "first": np.array(first), "all": np.ones(len(examples))}


def summarize(data, key, masks):
    results = []
    for group, mask in masks.items():
        w = mask.astype("d")
        n = float(w.sum())
        if not n:
            continue
        for label, stats in data.items():
            a, b, p, k = map(float, w @ stats[:, :4])
            results.append(dict(fold=key, group=group, method=label, n=n, **measure(a, b, p, k, n)))
    return results


def grade():
    from .absence_grade import readers
    from .absence_identity import training
    from .fact_data import article_records

    results = []
    panels = []
    raw = defaultdict(list)
    for fold in [*range(10), "closed"]:
        closed = fold == "closed"
        rows = list(entries(fold, "test"))
        lookup = training(fold, ("fit", "check", "select" if closed else "dev"))
        masks = classes(rows, lookup)
        if closed:
            for _, subject, lines, _ in article_records("fit"):
                for line in lines:
                    lookup.add(subject, line)
            masks.update({"also_2wiki_" + k: v for k, v in classes(rows, lookup).items()})
        with np.load(RESULTS / f"absence_{fold}_paired.npz") as f:
            data = {k: f[k] for k in readers(fold)}
        results.extend(summarize(data, fold, masks))
        if not closed:
            panels += rows
            for k, v in data.items():
                raw[k].append(v)
    joined = {k: np.concatenate(v) for k, v in raw.items()}
    weighted_rows = summarize(joined, "union", weighted(panels))
    write("absence_overlap_grade", results)
    write("absence_distinct_grade", weighted_rows)
    for r in weighted_rows:
        print(r["group"], r["method"], round(r["n"]), round(100 * r["f1"], 3))


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"upper": upper, "grade": grade}[job]()
