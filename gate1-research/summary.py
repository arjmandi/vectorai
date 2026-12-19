"""Paired ratios of sums and strongest aggregate static control per draw."""

import json
import sys

import numpy as np
from factor_lab import ROOT
from held import CAP, DEST, DIRECT, METHODS, RECORDS
from panel import LENGTHS, ORDERS, SOURCES

from common import save_csv, verify


def load(i, o, n=420):
    return json.loads((DEST / f"{i}-{o}-{n}.json").read_text())


def summarize(indices=SOURCES, save=True):
    n = len(indices)
    weights = np.vstack(
        [np.ones(n), np.random.default_rng(190126).multinomial(n, np.full(n, 1 / n), 10000)]
    )
    methods = (*METHODS, "teacher")
    table = []
    comparisons = []
    checks = []
    lengths = []
    for o in ORDERS:
        data = [load(i, o) for i in indices]
        arrays = {}

        def column(m, k, data=data):
            return np.array([r[m][k] for r in data])

        for method in methods:
            a = [r[method] for r in data]
            if method != "teacher":
                for i, r in zip(indices, a, strict=True):
                    file = verify(RECORDS / f"{i}-{o}-420" / method, r["sha256"])
                    assert file.stat().st_size == r["bytes"] == CAP
                    cost = sum(
                        r.get(k, 0)
                        for k in (
                            "header",
                            "membership",
                            "indices",
                            "scales",
                            "coefficients",
                            "padding",
                            "support_bytes",
                            "semantic",
                            "residual",
                            "payload",
                        )
                    )
                    assert cost == CAP

            def col(k, method=method):
                return column(method, k)

            row = {
                k: int(col(k).sum())
                for k in (
                    "positions",
                    "facts",
                    "clauses",
                    "questions",
                    "answers",
                    "strict",
                    "roles",
                    "negation",
                    "composition",
                    "denials",
                    "kept",
                    "added",
                    "matches",
                    "words",
                    "occupied",
                    "span48",
                    "span112",
                    "span224",
                    "eligible48",
                    "eligible112",
                    "eligible224",
                )
            }
            row.update(
                order=o,
                method=method,
                sources=n,
                rrse=100 * np.sqrt(col("sse").sum() / col("energy").sum()),
                fit_ms=1000 * col("fit_s").mean(),
                read_ms=1000 * col("read_s").mean(),
                solve_ms=1000 * col("solve_s").mean(),
                grade_ms=1000 * col("grade_s").mean(),
                reader_peak=col("reader_peak").max(),
                writer_peak=max(r.get("writer_peak", 0) for r in a),
                used=np.mean([r.get("bytes", 0) - r.get("padding", 0) for r in a]),
                membership=np.mean([r.get("membership", 0) for r in a]),
                both="",
                changed="",
                pairs="",
                unchanged="",
            )
            metrics = dict(rrse=np.sqrt((weights @ col("sse")) / (weights @ col("energy"))))
            for k, den in [
                ("strict", "questions"),
                ("clauses", "positions"),
                ("facts", "positions"),
            ]:
                metrics[k] = (weights @ col(k)) / (weights @ col(den))
            if o in ("edit42", "reworded"):
                both = np.array([r["pairs"]["both_verified"] for r in a])
                pairs = np.array([r["pairs"]["count"] for r in a])
                row.update(
                    both=int(both.sum()),
                    pairs=int(pairs.sum()),
                    changed=sum(r["pairs"]["changed"] for r in a),
                )
                metrics["both"] = (weights @ both) / (weights @ pairs)
                if o == "edit42":
                    row["unchanged"] = sum(r["unchanged"]["both_verified"] for r in a)
            arrays[method] = metrics
            table.append(row)
            if "audit" in a[0] and method in ("factor_ode", "local_ode"):
                audits = [r["audit"] for r in a]
                for when in ["before", "after"]:
                    check = dict(
                        order=o,
                        method=method,
                        stage=when,
                        sse_floor=sum(r[when]["sse_floor"] for r in audits),
                        sse=col("sse").sum(),
                        wrong_facts=row["positions"] - row["facts"],
                        wrong_clauses=row["positions"] - row["clauses"],
                        ref_rel=max(r["reference_relative"] for r in audits),
                        ref_facts=sum(r["reference_fact_changes"] for r in audits),
                        ref_clauses=sum(r["reference_clause_changes"] for r in audits),
                        ref_strict=sum(r["reference_strict"] for r in audits) - row["strict"],
                        slope_positive=sum(r["slope"] > 0 for r in audits),
                        beat_projection=sum(r["finite"]["benefit"] > 0 for r in audits),
                        unrounded_wins=sum(r["unrounded"]["benefit"] > 0 for r in audits)
                        if method == "factor_ode"
                        else "",
                    )
                    for k in ["facts", "wording"]:
                        for attr in ["conflicts", "forced"]:
                            check[k + "_" + attr] = sum(r[when][k][attr] for r in audits)
                    if when == "after":
                        assert (
                            check["facts_forced"] <= check["wrong_facts"]
                            and check["wording_forced"] <= check["wrong_clauses"]
                        )
                    checks.append(check)
        for candidate, group, rivals in [
            ("factor_ode", "all", DIRECT),
            ("factor_ode", "factor", ("factor_linear", "factor_direct")),
            ("product_ode", "product", ("product", "product_direct")),
            ("local_ode", "local", ("local_direct", "local_linear")),
        ]:
            for metric, v in arrays[candidate].items():
                primary = group == "all" and (
                    metric in ("strict", "rrse") or (metric == "both" and o == "edit42")
                )
                sign = -1 if metric == "rrse" else 1
                stack = np.stack([arrays[m][metric] for m in rivals])
                choice = np.argmax(sign * stack, axis=0)
                best = stack[choice, np.arange(len(choice))]
                delta = sign * 100 * (v - best)
                lo, hi, low, high = np.quantile(
                    delta[1:], [0.025, 0.975, 0.025 / 13, 1 - 0.025 / 13]
                )
                comparisons.append(
                    dict(
                        order=o,
                        group=group,
                        metric=metric,
                        primary=int(primary),
                        candidate=candidate,
                        rival=rivals[choice[0]],
                        draws=int((choice[1:] == choice[0]).sum()),
                        candidate_pct=100 * v[0],
                        best_pct=100 * best[0],
                        gain=delta[0],
                        lo=lo,
                        hi=hi,
                        adjusted_lo=low if primary else "",
                        adjusted_hi=high if primary else "",
                        passed=int(low > 0) if primary else "",
                    )
                )
                if primary:
                    print(
                        o,
                        metric,
                        rivals[choice[0]],
                        *[
                            round(x, 4)
                            for x in (100 * v[0], 100 * best[0], delta[0], lo, hi, low, high)
                        ],
                    )
    for length in LENGTHS:
        a = [load(i, "independent", length)["product"] for i in indices]
        row = dict(
            scenes=length,
            sources=n,
            perfect=sum(x["clauses"] == x["positions"] for x in a),
            full_scenes=min(x["full_scenes"] for x in a),
        )
        for k in ["strict", "questions", "clauses", "positions", "facts"]:
            row[k] = sum(x[k] for x in a)
        for k in ["semantic", "residual", "padding"]:
            row[k] = np.mean([x[k] for x in a])
        lengths.append(row)
    assert sum(r["primary"] for r in comparisons) == 13
    if save:
        assert tuple(indices) == SOURCES
        for name, rows in [
            ("scores", table),
            ("contrasts", comparisons),
            ("checks", checks),
            ("lengths", lengths),
        ]:
            save_csv(ROOT / (name + ".csv"), rows)
    return table, comparisons, checks, lengths


if __name__ == "__main__":
    if len(sys.argv) > 1:
        summarize(SOURCES[: int(sys.argv[1])], False)
    else:
        summarize()
