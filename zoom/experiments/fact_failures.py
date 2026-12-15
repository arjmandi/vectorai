"""Post-hoc decomposition of incorrect evidence sets by missing part of the relation."""

import sys
from collections import Counter, defaultdict
from time import perf_counter

from src.fact_metrics import plain
from src.two_scoring import surface

from .common import write
from .fact_evaluate import grading
from .fact_roster import stream


def assess(name, cache, method, verbose=False):
    if verbose and not name.endswith("_probe"):
        raise ValueError("Only print examples from the practice panel")
    totals = defaultdict(Counter)
    examples = Counter()
    start = perf_counter()
    for (row, q, key, guide), (h, rec) in zip(grading(name), stream(name, cache), strict=True):
        if q.qid != h:
            raise ValueError("Check question order")
        answer, quotes, shown, triples, operation, _ = rec[method]
        table = surface(q)
        all_ok = guide.triples(triples)[0][0]
        sp_ok = set(map(tuple, shown)) == key
        ans_ok = guide.words(answer)[1][0]
        for label in ("all", row["type"], "rule_" + operation):
            totals["questions", label].update(
                n=1,
                success=all_ok,
                support=sp_ok,
                answer=ans_ok,
                all=all_ok and sp_ok and ans_ok,
                triple_only=sp_ok and ans_ok and not all_ok,
                different_size=len(triples) != len(guide.targets),
            )
        for (u, r, v), (t, j, _, _, piece) in zip(triples, quotes, strict=True):
            if v != piece:
                raise ArithmeticError("Unbound relation object")
            a, b, c = map(plain, (u, r, v))
            possible = [(x, z) for x, y, z in guide.targets if y == b]
            hit = any(a in x and c in z for x, z in possible)
            subject = any(a in x for x, z in possible)
            value = any(c in z for x, z in possible)
            contains = any(
                v.lower() in table[t][i].lower()
                for title, i in key
                if t == title and i < len(table[t])
            )
            cause = (
                "ok"
                if hit
                else "role"
                if not possible
                else "subject"
                if value and not subject
                else "object"
                if subject and not value
                else "pair"
                if value and subject
                else "both"
            )
            for label in ("all", r, row["type"]):
                totals["slots", label].update(
                    n=1,
                    success=hit,
                    subject_right=subject,
                    value_right=value,
                    in_ref=contains,
                    location=(t, j) in key,
                    **{cause: 1},
                )
            if verbose and not hit and examples[cause] < 6:
                examples[cause] += 1
                print(cause, r, (u, t, v), row["evidences"], flush=True)
    records = []
    for cat in ("questions", "slots"):
        labels = [k for a, k in totals if a == cat]
        cols = sorted({k for x in labels for k in totals[cat, x]})
        for x in labels:
            v = totals[cat, x]
            records.append(dict(name=name, method=method, group=x, **{k: v[k] for k in cols}))
        print(cat, records[0], round(perf_counter() - start, 3), flush=True)
        write(f"fact_{name}_{cache}_{method}_errors_{cat}", records)
        records = []


if __name__ == "__main__":
    assess(*sys.argv[1:4], verbose="examples" in sys.argv[4:])
