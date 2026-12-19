"""State, evidence and geometry at fixed assignments and across grammars."""

import json

import numpy as np
from completion_run import DATA, DYNAMIC, INDICES, ORDERS, PACKETS
from factor_lab import CAP, ROOT

from common import save_csv, verify
from grade import weights


def report():
    data = [json.loads((DATA / f"{i}.json").read_text()) for i in INDICES]
    n = len(INDICES)
    w = weights(np.zeros(n), 851026)
    rows = []
    comps = []
    geometry = []
    for o in ORDERS:
        scores = {}
        paid = {}
        for m in data[0][o]["outcomes"]:
            vals = [x[o]["outcomes"][m] for x in data]

            def col(k, vals=vals):
                return np.array([x.get(k, 0) for x in vals])

            if m != "teacher":
                for i, v in zip(INDICES, vals, strict=True):
                    path = PACKETS / f"{i}-{o}-420" / m
                    blob = verify(path, v["sha256"]).read_bytes()
                    assert len(blob) == CAP and not any(blob[CAP - v["padding"] :])
                    assert (
                        sum(
                            v.get(k, 0)
                            for k in (
                                "header",
                                "membership",
                                "indices",
                                "scales",
                                "coefficients",
                                "semantic",
                                "residual",
                                "padding",
                            )
                        )
                        == CAP
                    )
                    if m != "product":
                        assert paid.setdefault(i, blob[32:]) == blob[32:]
            stats = scores[m] = dict(
                rrse=100 * np.sqrt((w @ col("sse")) / (w @ col("energy"))),
                verified=100 * (w @ col("strict")) / (w.sum(1) * 2520),
                clauses=100 * (w @ col("clauses")) / (w.sum(1) * 3780),
            )
            pair_count = pair_correct = 0
            if o in ("mixed", "edited"):
                both = np.array([v["pairs"]["both_verified"] for v in vals])
                both_n = np.array([v["pairs"]["count"] for v in vals])
                pair_count = int(both_n.sum())
                pair_correct = int(both.sum())
                assert pair_count == n * 252
                stats["both"] = 100 * (w @ both) / (w @ both_n)
            audit = [v["audit"] for v in vals if "audit" in v]
            rows.append(
                dict(
                    order=o,
                    method=m,
                    cap=0 if m == "teacher" else CAP,
                    rows=n * 3780,
                    questions=n * 2520,
                    **{
                        k: int(col(k).sum())
                        for k in (
                            "strict",
                            "facts",
                            "clauses",
                            "roles",
                            "negation",
                            "composition",
                            "kept",
                            "added",
                        )
                    },
                    pairs=pair_count,
                    both=pair_correct,
                    rrse=stats["rrse"][0],
                    fit_s=col("fit_s").mean(),
                    read_s=col("read_s").mean(),
                    reader_peak=col("reader_peak").max(),
                    writer_peak=col("writer_peak").max(),
                    ref_max=max((a["reference_relative"] for a in audit), default=""),
                    ref_facts=sum(a["reference_fact_changes"] for a in audit) if audit else "",
                    ref_clauses=sum(a["reference_clause_changes"] for a in audit) if audit else "",
                    ref_verified=sum(a["reference_strict"] for a in audit) if audit else "",
                )
            )
            if m == "ode":
                for stage in ("ideal", "wire"):
                    g = [v["geometry"][stage] for v in vals]

                    def arr(k, g=g):
                        return np.array([v[k] for v in g])

                    def ratio(num, arr=arr):
                        return 100 * np.sqrt((w @ num) / (w @ arr("target")))

                    projection = ratio(arr("missed"))
                    predicted = ratio(arr("observed"))
                    gain = projection - predicted
                    low, high = np.quantile(gain[1:], [0.025, 0.975])
                    geometry.append(
                        dict(
                            order=o,
                            stage=stage,
                            sources=n,
                            above_zero_slope=int((arr("slope") > 1.0e-8).sum()),
                            improved=int((arr("benefit") > 1.0e-8).sum()),
                            rounding_precludes=int((arr("damage") >= arr("missed") - 1.0e-8).sum()),
                            **{
                                k: arr(k).sum()
                                for k in (
                                    "initial_sse",
                                    "missed",
                                    "observed",
                                    "alignment",
                                    "emitted",
                                    "damage",
                                    "benefit",
                                )
                            },
                            drift=arr("drift").max(),
                            projection=projection[0],
                            rrse=predicted[0],
                            gain=gain[0],
                            lo=low,
                            hi=high,
                        )
                    )
        direct = [k for k in scores if k != "teacher" and k not in DYNAMIC]
        assert len(direct) == 8 and "product" in direct
        for candidate in ("ode", "relaxed"):
            for case, rivals in [
                ("all", direct),
                ("same", [k for k in direct if k != "product"]),
                ("subspace", ["identity", "once", "iterate"]),
                ("initial", ["identity"]),
                ("frozen", ["frozen_mass"]),
            ]:
                if case in ("subspace", "frozen") and candidate != "ode":
                    continue
                for metric, a in scores[candidate].items():
                    primary = case == "all" and metric != "clauses"
                    sign = -1 if metric == "rrse" else 1
                    stack = np.stack([scores[r][metric] for r in rivals])
                    idx = (stack * sign).argmax(0)
                    best = stack[idx, np.arange(len(idx))]
                    gain = sign * (a - best)
                    lo, hi, b, c = np.quantile(gain[1:], [0.025, 0.975, 0.025 / 24, 1 - 0.025 / 24])
                    comps.append(
                        dict(
                            order=o,
                            group=case,
                            metric=metric,
                            candidate=candidate,
                            rival=rivals[idx[0]],
                            score=a[0],
                            best=best[0],
                            gain=gain[0],
                            lo=lo,
                            hi=hi,
                            adjusted_lo=b if primary else "",
                            adjusted_hi=c if primary else "",
                            primary=int(primary),
                            passed=int(b > 0) if primary else "",
                        )
                    )
                    if primary:
                        print(
                            o,
                            candidate,
                            metric,
                            rivals[idx[0]],
                            *[round(v, 5) for v in (a[0], best[0], gain[0], lo, hi)],
                        )
    assert sum(r["primary"] for r in comps) == 24
    save_csv(ROOT / "completion-scores.csv", rows)
    save_csv(ROOT / "completion-comparisons.csv", comps)
    save_csv(ROOT / "completion-geometry.csv", geometry)


if __name__ == "__main__":
    report()
