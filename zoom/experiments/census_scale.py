"""Conditional display accounting on an existing training reserve and long synthetic fields."""

import argparse
from collections import Counter

import numpy as np

from src.census import solve
from src.census_positions import generate, positions
from src.membership import endpoints, vocabulary
from src.membership import solve as original
from src.referral_ties import digest_order
from src.vertex_study import verify

from .common import write
from .enumeration_fetch import verify as check_source
from .referral_fit import read

FLOOR = 0.2
SIZES = (64, 256, 1024, 4096, 16384, 65536, 262144, 1000000)
KINDS = ("equal", "peaks", "random", "rising", "perturbed")
PRICES = (1.0, 0.55, 0.35, 0.2)


def checks():
    for k in ("PLAN", "CORE", "SCALE", "EXPANSION"):
        verify("CENSUS-" + k + ".sha256")


def work(panel):
    total = len(panel.spans)
    return dict(
        rows=total,
        payload=panel.conditional[:, 1:].size * 8 + panel.spans.nbytes,
        allocated=panel.conditional.nbytes + panel.spans.nbytes,
        **panel.work,
    )


def stress(start, stop):
    rows = []
    for n in SIZES:
        if not start <= n <= stop:
            continue
        for kind in KINDS:
            if kind == "perturbed" and n > 1024:
                continue
            s = generate(kind, n)
            ans = positions(s, FLOOR)
            item = work(ans)
            if (
                item["passed"] > 4 * (n + 3) / FLOOR * np.exp(2e-8)
                or item["inspected"] > 4 * n + 2 * item["passed"]
            ):
                raise ArithmeticError("Exceeded scan bound")
            if kind in ("rising", "equal") and not item["stationary"]:
                raise ArithmeticError("Missed equal slopes")
            if kind == "perturbed" and item["leaders"] != item["possible"]:
                raise ArithmeticError("Not adversarial")
            if kind == "rising" and item["leaders"] != n:
                raise ArithmeticError("Expected one per length")
            if kind == "equal" and item["leaders"] != 1:
                raise ArithmeticError("Expected one singleton")
            if kind in ("equal", "rising", "perturbed"):
                baseline = 1 if kind == "equal" else item["possible"]
                if n <= 1024:
                    before = positions(s, FLOOR, translate=False)
                    expected = n if kind == "equal" else baseline
                    if before.work["leaders"] != expected:
                        raise ArithmeticError("Different bound without translation")
                    del before
            penalty = work_bound(n, kind)
            rows.append(dict(field=kind, n=n, record_pairs=penalty, **item))
            print(kind, n, item["leaders"], item["rows"], item["inspected"], flush=True)
            del ans, s
    return rows


def work_bound(n, kind):
    if kind == "equal":
        return n
    if kind in ("rising", "perturbed"):
        return n * (n + 1) // 2
    return ""


def strategies(panel):
    ordinary = panel.mixture()
    support = np.isfinite(panel.logz)
    choices = [(f"count{i}", np.eye(4)[i]) for i in range(1, 4) if support[i]]
    return [("ordinary", ordinary), *choices]


def comparison(s, vocab, source, fast):
    if source == "name":
        target = solve(s, vocab, 0, dense=True)
    else:
        target = positions(s, FLOOR, dense=True)
    lookup = {tuple(q): i for i, q in enumerate(target.spans)}
    ids = np.array([lookup[tuple(q)] for q in fast.spans], int)
    if len(set(ids)) != len(ids) or not np.array_equal(fast.conditional, target.conditional[ids]):
        raise ArithmeticError("Different retained probabilities")
    hidden = np.ones(len(target.spans), bool)
    hidden[ids] = False
    if np.max(target.conditional[hidden], initial=0.0) >= FLOOR:
        raise ArithmeticError("An above-price candidate went missing")
    result = Counter(rows=len(target.spans), comparisons=0, changed=0)
    for _, w in strategies(fast):
        if not np.allclose(fast.logz, target.logz, atol=0, rtol=0):
            raise ArithmeticError("Different law")
        for t in PRICES:
            a = fast.select(w, t)
            b = target.select(w, t)
            result["comparisons"] += 1
            if not np.array_equal(a, b):
                result["changed"] += 1

                def score(m, w=w, t=t):
                    p, e = m.probabilities(w)
                    ix = m.plan(w).choose(t)
                    return p[ix].sum() - len(ix) * t if len(ix) else e - t

                if abs(score(fast) - score(target)) > 1e-10:
                    raise ArithmeticError("Lost objective")
    return result


def real():
    verify("ENUMERATION-ENDS.sha256")
    check_source("MultiSpanQA_expand_data.zip")
    data, raw = read("reserve")
    selected = [i for i in np.argsort(digest_order(data)) if len(data[i].x.words) <= 192]
    audit = set(selected[:64])
    tests = {k: Counter() for k in ("address", "name")}
    counts = {k: Counter() for k in tests}
    decision = {}
    gap = 0.0
    for i, (r, z) in enumerate(zip(data, raw, strict=True)):
        s = endpoints(z, 0.75)
        vocab = vocabulary(r.x.words)
        name = solve(s, vocab, FLOOR)
        address = positions(s, FLOOR)
        base = original(s, vocab, 0.025, 0.25)
        before, empty = base.probabilities()
        p, e = name.probabilities(name.mixture())
        gap = max(gap, abs(e - empty))
        mapping = dict(zip(map(tuple, name.spans), p, strict=True))
        for edge, value in zip(base.spans, before, strict=True):
            if tuple(edge) in mapping:
                gap = max(gap, abs(value - mapping[tuple(edge)]))
            elif value >= FLOOR:
                raise ArithmeticError("Old conditional answer missing")
        for t in PRICES:
            out = name.select(name.mixture(), t)
            if not np.array_equal(out, base.select(t)):
                raise ArithmeticError("Old choices changed")
        for key, panel in (("address", address), ("name", name)):
            counts[key].update(work(panel))
            counts[key].update(requests=1, words=len(s))
            if i in audit:
                tests[key].update(comparison(s, vocab, key, panel))
                tests[key].update(requests=1)
            for mode, w in strategies(panel):
                previous = set()
                for price in PRICES:
                    shown = set(map(tuple, panel.select(w, price)))
                    if not previous <= shown:
                        raise ArithmeticError("Failure to nest")
                    stat = decision.setdefault((key, mode, price), Counter())
                    stat.update(
                        requests=1,
                        shown=len(shown),
                        new=len(shown - previous),
                        silent=int(not shown),
                    )
                    previous = shown
    if gap > 1e-9:
        raise ArithmeticError("Membership probability changed")
    fields = sorted({k for summary in counts.values() for k in summary})
    write(
        "census_search",
        [dict(identity=k, **{v: r.get(v, "") for v in fields}) for k, r in counts.items()],
    )
    write(
        "census_dense",
        [dict(identity=k, **r, original_max=gap if k == "name" else "") for k, r in tests.items()],
    )
    write(
        "census_classes",
        [dict(identity=k, mode=m, price=p, **r) for (k, m, p), r in decision.items()],
    )
    print("verified", len(data), gap, tests, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("small", "large", "reserve"))
    mode = parser.parse_args().mode
    checks()
    if mode == "reserve":
        real()
    else:
        rows = stress(1, 65536) if mode == "small" else stress(262144, 1000000)
        write("census_" + mode, rows)


if __name__ == "__main__":
    main()
