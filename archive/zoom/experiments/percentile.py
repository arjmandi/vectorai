"""Sensitivity of the originally specified adjusted intervals to simulation error."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from time import perf_counter

from src.percentile import TAILS, bounds, pooled
from src.vertex_study import verify

from .common import tokens, write
from .triangle_grade import VIEWS, index, novels, selected, table
from .turn_score import unknown

FIRST = (("brief1536", "original1536"), ("brief1536", "brief256"), ("brief1536", "sham"))
AUX = (("original1536", "original256"), ("brief_gain", "original_gain"))


def exact(entry, view):
    output = entry.trial.text[view]
    a = tokens(output)
    b = tokens(entry.ref)
    num = sum((Counter(a) & Counter(b)).values())
    v = Fraction(0) if unknown(output) or not num else Fraction(2 * num, len(a) + len(b))
    if abs(float(v) - entry.values[view]["f1"]) > 1e-14:
        raise ArithmeticError("Mismatch in exact F1")
    return v


def read():
    book = [x for x in selected("all") if x[0] == "book"]
    groups = defaultdict(list)
    for k, item in novels(book):
        groups[k].append(item)
    hops = {}
    for wave in (4, 5, 6):
        for v in table(f"brief_book{wave}_items"):
            h = int(v["hop"])
            if hops.setdefault(v["item"], h) != h or int(v["wave"]) != wave:
                raise ArithmeticError("Difficulty changed")
    panel = index(groups, "book", 2)
    if len(hops) != 228 or len(panel) != 10:
        raise ArithmeticError("Incomplete panel")
    return panel, hops


def contrast(panel, hops, view, lhs, rhs):
    old = {
        (r["role"], r["base"]): r
        for r in table("triangle_contrasts")
        if r["study"] == "book"
        and r["metric"] == "f1"
        and r["path"] == VIEWS[view]
        and r["group"] == "all"
    }[lhs, rhs]
    spec = dict(path=VIEWS[view], role=lhs, base=rhs, main=int((lhs, rhs) in FIRST))
    groups = defaultdict(list)
    for k, e in panel["brief256"].items():

        def val(key, idx=k):
            if key.endswith("_gain"):
                return val(key[:-5] + "1536", idx) - val(key[:-5] + "256", idx)
            return exact(panel[key][idx], view)

        diff = val(lhs) - val(rhs)
        for group, name in (("title", e.group), ("wave", e.wave), ("hop", hops[k]), ("all", 0)):
            groups[group, name].append(diff)
    by = []
    values = []
    for (g, i), v in sorted(groups.items()):
        if g == "title":
            if len(v) != 12:
                raise ArithmeticError("Unbalanced titles")
            values.append(pooled(v))
        by.append(
            dict(
                **spec,
                group=g,
                unit=i,
                n=len(v),
                mean=float(pooled(v)),
                num=pooled(v).numerator,
                den=pooled(v).denominator,
                better=sum(t > 0 for t in v),
                worse=sum(t < 0 for t in v),
            )
        )
    if len(values) != 19 or abs(float(pooled(values)) - float(old["change"])) > 1e-14:
        raise ArithmeticError("Changed point estimate")
    return spec, old, by, values


def calculate(spec, old, values):
    out = []
    prev = {}
    drops = [pooled(values[:i] + values[i + 1 :]) for i in range(len(values))]
    for g in (10000, 100000):
        z = bounds(values, g)
        q = {}
        for i, k in enumerate(TAILS):
            if k in prev:
                if max(z.lower[i], prev[k][0]) > min(z.upper[i], prev[k][1]):
                    raise ArithmeticError("Disjoint quantiles")
            prev[k] = (z.lower[i], z.upper[i])
            q["q" + str(k) + "_lo"] = float(z.lower[i])
            q["q" + str(k) + "_hi"] = float(z.upper[i])
        lo, hi = z.finite()
        out.append(
            dict(
                **spec,
                grid=g,
                draws=z.draws,
                point=float(pooled(values)),
                seed_lo=old["adjusted_lo"],
                seed_hi=old["adjusted_hi"],
                **q,
                nonpositive_lo=z.strict,
                nonpositive_hi=z.weak,
                probability_lo=z.strict / z.draws,
                probability_hi=z.weak / z.draws,
                finite_lo=float(lo),
                finite_hi=float(hi),
                better_titles=sum(v > 0 for v in values),
                worse_titles=sum(v < 0 for v in values),
                omit_lo=float(min(drops)),
                omit_hi=float(max(drops)),
            )
        )
    return out


def run(check):
    for file in (
        "TRIANGLE-REPLAY-ALL",
        "TRIANGLE-SCORE",
        "TRIANGLE-SCORE-CODE",
        "TURN_BRIEF_RESULTS",
        "PERCENTILE-PLAN",
        "PERCENTILE-CODE",
    ):
        verify(file + ".sha256")
    panel, hops = read()
    rows = []
    grouped = []
    for view in (0, 2):
        for lhs, rhs in (*FIRST, *AUX):
            start = perf_counter()
            spec, old, by, values = contrast(panel, hops, view, lhs, rhs)
            grouped.extend(by)
            if not check:
                rows.extend(calculate(spec, old, values))
            print(VIEWS[view], lhs, rhs, len(values), round(perf_counter() - start, 3), flush=True)
    if not check:
        write("percentile_checks", rows)
        write("percentile_groups", grouped)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
