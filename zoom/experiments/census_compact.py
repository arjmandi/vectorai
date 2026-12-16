"""Verify the exact address screen, including two distinct failures of the prefix argument."""

from collections import Counter

import numpy as np

from src.census_compact import changed, compact, counts
from src.census_positions import positions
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
    for i, (_, z) in enumerate(zip(data, raw, strict=True)):
        s = endpoints(z, 0.75)
        old = positions(s, FLOOR)
        fast = compact(s, FLOOR)
        total.update(work(fast))
        total.update(requests=1, before=len(old.spans), words=len(s))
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
        raise ArithmeticError("Changed exact decisions")
    write("census_compact_real", [dict(**total, **{"dense_" + k: v for k, v in dense.items()})])
    print("reserve", len(data), total["before"], total["rows"], flush=True)


def stress():
    results = []
    proof = []
    for n in SIZES:
        for name in (*KINDS, "early", "middle", "unequal"):
            runnable = n <= 1024 or name not in ("middle", "unequal")
            if name not in ("peaks", "random"):
                full, first, second = counts(n, name)
                proof.append(
                    dict(
                        field=name,
                        n=n,
                        raw=full,
                        prefix=first,
                        certificate=second,
                        ran=int(runnable),
                    )
                )
            if not runnable:
                continue
            s = changed(name, n)
            answer = compact(s, FLOOR)
            item = work(answer)
            if name not in ("peaks", "random"):
                if item["leaders"] != second:
                    raise ArithmeticError("Wrong number of candidates")
                if n <= 1024:
                    prior = compact(s, FLOOR, defects=False)
                    if prior.work["leaders"] != first:
                        raise ArithmeticError("Prefix bound mismatch")
                    del prior
            if n <= 256:
                test = comparison(s, None, "address", answer)
                if test["changed"]:
                    raise ArithmeticError("Changed synthetic answers")
            results.append(dict(field=name, n=n, endpoint_bytes=s.nbytes, **item))
            print(name, n, item["leaders"], item["rows"], flush=True)
            del answer, s
    write("census_compact_fields", results)
    write("census_compact_growth", proof)


def main():
    checks()
    for k in ("RESERVE", "SHORT", "LARGE", "COMPACT", "DEFECT", "TRIM"):
        verify(f"CENSUS-{k}.sha256")
    real()
    stress()


if __name__ == "__main__":
    main()
