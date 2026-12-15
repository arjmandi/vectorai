"""Check which reference convention held in the training questions."""

import sys
from collections import Counter, defaultdict
from types import SimpleNamespace

from src.fact_labels import mask_question
from src.fact_subject import MODES, spelling

from .common import write
from .fact_evaluate import grading
from .fact_roster import stream


def compare(name, method="remember"):
    if not name.endswith("_probe"):
        raise ValueError("Check partition")
    counts = defaultdict(Counter)
    cache = "flow64_4_sample"
    for (row, q, _key, guide), (ident, values) in zip(
        grading(name), stream(name, cache), strict=True
    ):
        if q.qid != ident:
            raise ValueError("Check order")
        answer, quotes, display, triples, operation, pay = values[method]
        known = mask_question(q.question, [t for t, *_ in quotes])[1]
        parts = [SimpleNamespace(name=t, named=t in known) for t, *_ in quotes]
        default = tuple(s for s, _, _ in triples)
        if len(default) != len(parts):
            raise ValueError("Check evidence")
        results = {}
        for rule in MODES:
            names = spelling(rule, operation, parts, [v[1:] for v in quotes], default)
            predicted = tuple((s, r, v) for s, (_, r, v) in zip(names, triples, strict=True))
            if predicted not in results:
                results[predicted] = guide.triples(predicted)
            standard, match = results[predicted]
            for group in ("all", row["type"]):
                counts[rule, group].update(
                    n=1, exact=standard[0], matches=match[0], changes=int(names != default)
                )
    rows = []
    for (rule, group), stats in counts.items():
        rows.append(
            dict(name=name, rule=rule, group=group, **stats, em=stats["exact"] / stats["n"])
        )
        if group == "all":
            print(rows[-1], flush=True)
    write(f"fact_{name}_subjects", rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        compare(job)
