"""Test the fast switching policy and inspect conditional values for every word."""

import argparse
import time

import numpy as np
import pandas as pd

from src.reveal_audit import audit, guard
from src.reveal_bounds import contract
from src.reveal_view import NODES, changed

from .common import write
from .reveal_bound_test import make, series
from .session_data import build

TOL = (0.0, 1e-8, 1e-6, 1e-4)
MODES = ("exact", "limited", "switch32", "switch128", "silent", "rough")


def run(s, method):
    if method == "exact":
        return s.solve(), 0.0, 0.0, 0
    if method == "limited":
        r = contract(s)
    else:
        tol, limit = dict(
            switch32=(1e-8, 32), switch128=(1e-8, 128), silent=(0.0, 32), rough=(1e-4, 9)
        )[method]
        r = guard(s, tol, limit)
    return r.plan, r.negative, r.positive, r.reductions


def compare(s, case, j, rep, rng):
    result = {}
    out = []
    n = len(s.site)
    for k, m in enumerate(rng.permutation(MODES).tolist()):
        t = time.perf_counter()
        v, lo, hi, calls = run(s, m)
        elapsed = time.perf_counter() - t
        result[m] = v
        true = s.value(v.release)
        out.append(
            dict(
                case=case,
                identity=j,
                rep=rep,
                method=m,
                order=k,
                n=n,
                seconds=elapsed,
                history=v.cells * 16,
                bound=(hi - lo) / n,
                estimate=v.utility,
                actual=true,
                upper=v.utility + hi,
                arcs=v.segments / n,
                max_arcs=v.peak,
                calls=calls,
            )
        )
    exact = result["exact"]
    for row in out:
        row["violation"] = (exact.utility - row["upper"]) / n
        row["gap"] = (exact.utility - row["actual"]) / n
        row["edits"] = changed(exact, result[row["method"]])
        assert row["violation"] < 1e-9 and row["gap"] >= -1e-9
        assert row["gap"] <= row["bound"] + 1e-9
    return out, result


def diagnose(s, case, j, decisions, rng, stress=False):
    n = len(s.site)
    exact = decisions["exact"]
    proof = decisions["switch32"]
    # Fixed independent witnesses. A feasible near-optimal plan can disprove a guarantee.
    probes = [(x, s.value(x.release)) for x in decisions.values()]
    if not stress:
        for i in [1, 2, 4, 8, 16, 32, 64]:
            v = s.grid(s.refine(i))
            probes.append((v, s.value(v.release)))
    out = []
    plans = [("switch32", 1e-8, 32, proof)]
    if not stress:
        plans.extend([("exact", 0.0, 32, exact), ("rough", 1e-4, 9, decisions["rough"])])
    for h in rng.permutation(len(plans)):
        method, epsilon, limit, witness = plans[h]
        t = time.perf_counter()
        a = audit(s, witness.release, TOL, tolerance=epsilon, after=limit)
        dt = time.perf_counter() - t
        assert (a.upper >= exact.utility - 1e-9 * n).all()
        assert (a.upper <= exact.utility + a.loss_bound + 1e-9 * n).all()
        for price, b in zip(TOL, a.bands, strict=True):
            # For a lower bound use strict feasibility, except the solved witness itself.
            good = [q for q, value in probes if value >= exact.utility - price * n + 1e-11 * n]
            assert b.covers(exact.release, 1e-7) and b.covers(witness.release)
            for q in good:
                assert b.covers(q.release, 1e-7)
            row = dict(
                case=case,
                identity=j,
                n=n,
                method=method,
                seconds=dt,
                history=a.storage,
                steps=a.updates,
                pieces=a.pieces,
                epsilon=price,
                bound=a.loss_bound / n,
                max_excess=(max(a.upper) - exact.utility) / n,
                slop=a.padding,
                eligible=len(good),
                fraction=b.unresolved,
                peak=b.peak(),
            )
            for ix, (tick, cap) in enumerate(zip(NODES[1:-1], (48, 144), strict=True)):
                level = ("tiny", "short")[ix]
                row[level + "_clipped"] = len(exact.show(tick)) > cap
                for c in (None, cap):
                    tag = level + ("_raw" if c is None else "")
                    sure, possible = b.screen(tick, c)
                    show = exact.show(tick, c)
                    near = np.zeros(n, bool)
                    best = np.zeros(n, bool)
                    best[show] = True

                    def verify(x, inside=sure, outside=possible):
                        return np.all(~inside | x) and np.all(outside | ~x)

                    assert verify(best)
                    for q in good:
                        visible = np.zeros(n, bool)
                        visible[q.show(tick, c)] = True
                        assert verify(visible)
                        near |= best ^ visible
                    row[tag + "_blocked"] = int(np.sum(possible ^ sure))
                    row[tag + "_decided"] = bool(np.array_equal(sure, possible))
                    row[tag + "_different"] = int(near.sum())
            out.append(row)
    return out


def describe(rows, tag):
    df = pd.DataFrame(rows)
    out = []
    for (case, method, eps), view in df.groupby(["case", "method", "epsilon"]):
        z = dict(
            case=case,
            method=method,
            epsilon=eps,
            n=len(view),
            words=view.n.sum(),
            seconds=view.seconds.sum(),
            max_history=view.history.max(),
            mean_history=view.history.mean(),
            max_bound=view.bound.max(),
            max_excess=view.max_excess.max(),
            peak=view.peak.max(),
            fraction=(view.fraction @ view.n) / view.n.sum(),
        )
        for label in ["tiny", "short", "tiny_raw", "short_raw"]:
            z[label] = view[label + "_decided"].mean()
            z[label + "_blocked"] = int(view[label + "_blocked"].sum())
            z[label + "_changed"] = int((view[label + "_different"] > 0).sum())
        z["both"] = (view.tiny_decided & view.short_decided).mean()
        z["uncapped"] = (view.tiny_raw_decided & view.short_raw_decided).mean()
        z["either"] = ((view.tiny_different > 0) | (view.short_different > 0)).sum()
        out.append(z)
    write(tag + "_audit_events", rows)
    write(tag + "_audit", out)
    print(
        pd.DataFrame(out)[
            [
                "case",
                "method",
                "epsilon",
                "seconds",
                "fraction",
                "tiny",
                "short",
                "both",
                "uncapped",
                "either",
            ]
        ].to_string(index=False),
        flush=True,
    )


def evaluate(task):
    rng = np.random.default_rng(79580)
    events = []
    diagnostics = []
    stress = task == "stress"
    for m in MODES:
        run(make("learning", 16), m)
    if stress:
        for kind, n in [
            ("opposite", 65536),
            ("learning", 1048576),
            ("smooth", 8192),
            ("asymmetric", 8192),
        ]:
            s = make(kind, n)
            case = f"{kind}_{n}"
            for rep in range(7 if n < 100000 else 3):
                v, decisions = compare(s, case, 0, rep, rng)
                events.extend(v)
                print(case, rep, round(sum(q["seconds"] for q in v), 3), flush=True)
                if rep == 0:
                    diagnostics.extend(diagnose(s, case, 0, decisions, rng, True))
                del decisions
            del s
    else:
        data = build("test")
        for rep in range(5):
            for j in rng.permutation(len(data)):
                v, decisions = compare(data[j][1], "book", j, rep, rng)
                events.extend(v)
                if rep == 0:
                    diagnostics.extend(diagnose(data[j][1], "book", j, decisions, rng))
            print(rep, len(events), len(diagnostics), flush=True)
    tag = f"reveal_guard_{task}"
    series(events, tag)
    describe(diagnostics, tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["book", "stress"])
    a = p.parse_args()
    evaluate(a.task)
