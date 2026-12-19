"""Independent unrestricted enumeration and exact witnesses for the four tests."""

import sys
from collections import Counter
from itertools import combinations_with_replacement, product

import numpy as np

from src.lime import NAMES, Study, bag
from src.olive import decisions
from src.pine_data import receipt
from src.rowan import check
from src.velocity_store import check_seals

from .common import write


def words(k, n):
    return [t for j in range(1, k + 1) for t in combinations_with_replacement(range(n), j)]


def assess(k, a, panel, slate=None):
    s = Study.make(k, a, panel)
    bounds = s.audit()
    own = s.own()
    m, _ = s.totals()
    key = s.rows.get(s.a, 0)
    remaining = m[1:]
    remaining[len(a) - 1] -= key
    (uniform, cap, length, hist), _ = decisions(len(a), key, tuple(remaining))
    if hist >= 0:
        check(own >= bounds[1][0] and (hist == 0 or own > bounds[1][0]))
    if slate is not None:
        check(a == s.a and s.direct(a) == own)
        for level, (expected, _) in zip(NAMES, bounds, strict=True):
            model = Study.make(k, a, s.completion(level))
            # The fresh word can be relabeled as the first unused symbol.
            check(model.fresh <= 4)
            test = max(model.direct(r) for r in slate if r != a)
            check(test == expected)
            if level == "all":
                check(test == max(s.direct(r) for r in slate if r != a))
    out = [(own > y) - (own < y) for y, _ in bounds]
    check(out == sorted(out))
    return dict(
        cap_limit=k,
        proposal=len(a),
        mass=s.weight,
        peak=key,
        unit=s.unit,
        own=own,
        uniform=uniform,
        cap=cap,
        length=length,
        histogram=hist,
        **dict(zip(NAMES, out, strict=True)),
        **{name + "_high": y for name, (y, _) in zip(NAMES, bounds, strict=True)},
    )


def exact(k):
    alphabet = words(k, 3)
    menu = words(k, 4)
    for a in alphabet:
        for i, j in product([(), *alphabet], repeat=2):
            law = Counter({i: 3})
            law[j] += 1
            yield assess(k, a, law, menu)
        for i, j in combinations_with_replacement([(), *alphabet], 2):
            yield assess(k, a, Counter([i, j]), menu)


def bigger(k):
    rng = np.random.default_rng(2026121807 + k)

    def draw(n):
        return bag(map(int, rng.integers(n, size=int(rng.integers(1, k + 1)))))

    for j in range(256):
        n = (2, 4, 8, k * 2)[j % 4]
        a = draw(n)
        p = Counter({(): j % 5})
        for _ in range(1 + j % 13):
            p[draw(n)] += int(rng.integers(1, 23))
        p[a] += int(round((j % 15) / 5 * sum(p.values())))
        yield assess(k, a, p)


def summary(stage, k, rows):
    data = list(rows)
    out = dict(
        stage=stage,
        k=k,
        count=len(data),
        rivals=len(words(k, 4)) - 1 if stage == "enumeration" else 0,
    )
    for name in ("uniform", "cap", "length", "histogram", *NAMES):
        out[name] = sum(r[name] > 0 for r in data)
        out[name + "_ties"] = sum(r[name] == 0 for r in data)
    check(out["all"] >= out["covered"] >= out["overlap"] >= out["mean"])
    check(out["overlap"] >= out["histogram"] >= out["length"] >= out["cap"] >= out["uniform"])
    out["mean_only"] = sum(r["mean"] == 1 and r["histogram"] < 1 for r in data)
    out["hist_only"] = sum(r["histogram"] == 1 and r["mean"] < 1 for r in data)
    out["unobserved"] = sum(r["all"] == 1 and r["peak"] == 0 for r in data)
    print(out, flush=True)
    return out


def main(checking):
    check_seals("LIME-PLAN", "LIME-CORE", "LIME-CODE", "OLIVE-CORE")
    counts = [summary("enumeration", k, exact(k)) for k in (1, 2, 3)]
    public = []
    for k in (4, 8, 16, 30):
        rows = list(bigger(k))
        counts.append(summary("synthetic", k, rows))
        public.extend(rows)
    for stem, items in (("lime_counts", counts), ("lime_laws", public)):
        if checking:
            check(receipt(stem) == [{k: str(v) for k, v in r.items()} for r in items])
        else:
            write(stem, items)


if __name__ == "__main__":
    main({"verify": True, "export": False}[sys.argv[1]])
