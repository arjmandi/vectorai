"""Separate cost of deciding first place from the cost of retaining all additional addresses."""

from collections import Counter

import numpy as np

from src.census_compact import compact, counts
from src.chord import chord, field
from src.membership import endpoints
from src.referral_ties import digest_order
from src.vertex_study import verify

from .census_scale import FLOOR, KINDS, PRICES, SIZES, checks, comparison, strategies, work
from .common import write
from .enumeration_fetch import verify as check_source
from .referral_fit import read


def real():
    verify("ENUMERATION-ENDS.sha256")
    check_source("MultiSpanQA_expand_data.zip")
    data, raw = read("reserve")
    selected = [i for i in np.argsort(digest_order(data)) if len(data[i].x.words) <= 192]
    audit = set(selected[:64])
    total = Counter()
    dense = Counter()
    for i, z in enumerate(raw):
        s = endpoints(z, 0.75)
        old = compact(s, FLOOR)
        fast = chord(s, FLOOR)
        total.update(work(fast))
        total.update(
            requests=1,
            words=len(s),
            before=len(old.spans),
            old_leaders=old.work["leaders"],
            old_exact=old.work["exact"],
        )
        if i in audit:
            dense.update(comparison(s, None, "address", fast))
            dense.update(requests=1)
        for _, w in strategies(old):
            p, e = fast.probabilities(w)
            q, f = old.probabilities(w)
            if abs(max(e, p.max(initial=0)) - max(f, q.max(initial=0))) > 1e-10:
                raise ArithmeticError("Lost singleton")
            for t in PRICES:
                total.update(
                    comparisons=1,
                    changes=int(not np.array_equal(fast.select(w, t), old.select(w, t))),
                )
    if total["changes"] or dense["changed"]:
        raise ArithmeticError("Different decisions")
    write("chord_real", [dict(**total, **{"dense_" + k: v for k, v in dense.items()})])
    print("reserve", total["comparisons"], total["old_leaders"], total["leaders"], flush=True)


def known(kind, n):
    if n < 64 or n % 2:
        raise ValueError("Check scale sequence")
    tri = n * (n + 1) // 2
    new = {
        "equal": 1,
        "rising": 2,
        "perturbed": 4,
        "early": n + 1,
        "middle": n // 2 + 3,
        "unequal": n + 1,
        "concave": tri,
    }
    if kind not in new:
        return None
    old = tri if kind == "concave" else counts(n, kind)[-1]
    return old, new[kind]


def stress():
    results = []
    rule = []
    dense = []
    for n in SIZES:
        for name in (*KINDS, "early", "middle", "unequal", "concave"):
            k = known(name, n)
            run = n <= 1024 or name != "concave"
            if k is not None:
                old, new = k
                rule.append(dict(field=name, n=n, prior=old, leaders=new, ran=int(run)))
            if not run:
                continue
            s = field(name, n)
            fast = chord(s, FLOOR)
            stats = work(fast)
            if stats["leaders"] != stats["singles"] + stats["long_pairs"]:
                raise ArithmeticError("Inconsistent winner count")
            if k is not None:
                if stats["leaders"] != new:
                    raise ArithmeticError("Unexpected count")
                if n <= 1024 and compact(s, FLOOR).work["leaders"] != old:
                    raise ArithmeticError("Inconsistent old results")
            if n <= 256:
                test = comparison(s, None, "address", fast)
                dense.append(dict(field=name, n=n, **test))
            if (
                stats["passed"] > 4 * (n + 3) / FLOOR * np.exp(2e-8)
                or stats["inspected"] > 4 * n + 2 * stats["passed"]
            ):
                raise ArithmeticError("Exceeded scan bound")
            results.append(dict(field=name, n=n, endpoint_bytes=s.nbytes, **stats))
            print(name, n, stats["leaders"], stats["rows"], flush=True)
            del fast, s
    write("chord_fields", results)
    write("chord_rules", rule)
    write("chord_dense", dense)


if __name__ == "__main__":
    checks()
    for name in ("CENSUS-TRIM", "CENSUS-SAFETY", "CHORD-PLAN", "CHORD-CODE"):
        verify(name + ".sha256")
    real()
    stress()
