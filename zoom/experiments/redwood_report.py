"""Audit of the original and revised numerical comparison. No scores, text or weights."""

import sys
from collections import Counter

import numpy as np

from src.juniper import demand
from src.redwood import RULES
from src.velocity_store import check_seals

from .common import write
from .juniper_report import DEEP, records
from .juniper_run import SIZES

TARGETS = (1.10, 1.05, 1.02)


def series(rows):
    groups = {}
    for value in rows:
        mode = value["method"]
        i = int(value["index"])
        demand(mode in RULES and 0 <= i < len(SIZES))
        n, w = SIZES[i]
        key = (i, mode)
        part = groups.setdefault(key, [])
        x = {k: float(v) for k, v in value.items() if k not in ("reason", "method")}
        j = len(part)
        demand(
            np.isfinite(list(x.values())).all()
            and (x["levels"], x["width"]) == (n, w)
            and x["iteration"] == j
            and 0 <= j <= 32
            and x["rank"] >= 1
            and x["relative"] >= 1 - 1e-8
            and 0 < x["init"] <= x["wall"]
            and x["changed"] in (0, 1)
            and x["bad"] in (0, 1)
            and x["bad"] + x["changed"] <= 1
            and x["discrepancy"] <= 1.01e-10
            and 0 <= x["correction"] <= 2e-10
            and 0 <= x["drift"] <= 2e-10
        )
        if part:
            old = part[-1]
            demand(
                x["rank"] == old["rank"] and x["wall"] > old["wall"] and x["init"] == old["init"]
            )
            demand(0 < x["attempt"] <= 1 and 0 < x["desired"] <= 1)
            if x["changed"]:
                demand(value["reason"] == "ok")
                demand(
                    np.isclose(x["logdet"] - old["logdet"], x["increase"], atol=1e-10, rtol=1e-9)
                    and x["increase"] - x["required"] >= -1.01e-10 * x["rank"]
                )
            else:
                demand(x["logdet"] == old["logdet"] and x["relative"] == old["relative"])
            if j > 1 and mode not in ("unit",) and not (mode == "hybrid" and j == 3):
                demand(x["desired"] == min(1.0, old["attempt"] * (2.0 if old["changed"] else 0.5)))
        else:
            demand(
                x["attempt"] == x["desired"] == x["bad"] == x["changed"] == 0
                and value["reason"] == "initial"
            )
        part.append(x)
        best = min(part, key=lambda a: a["relative"])
        demand(
            x["accepted"] == sum(a["changed"] for a in part)
            and x["rejections"] == j - x["accepted"]
            and x["invalid"] == sum(a["bad"] for a in part)
            and x["best"] == best["relative"]
            and x["when"] == best["iteration"]
            and np.isclose(x["gain"], (x["logdet"] - part[0]["logdet"]) / x["rank"], atol=1e-11)
        )
    demand(
        len(groups) == len(SIZES) * len(RULES) and all(len(part) == 33 for part in groups.values())
    )
    return groups


def matches(groups, original):
    same = set()
    for r in original:
        i = int(r["index"])
        j = int(r["iteration"])
        mode = r["method"]
        if mode not in ("unit", "exp"):
            continue
        key = (i, mode, j)
        demand(key not in same and 0 <= j <= 16)
        same.add(key)
        x = groups[i, mode][j]
        for k in ("accepted", "invalid", "rejections", "rank"):
            demand(x[k] == float(r[k]))
        for k in ("relative", "logdet"):
            demand(np.isclose(x[k], float(r[k]), rtol=2e-10, atol=1e-11))
    demand(len(same) == len(SIZES) * 17 * 2)
    for i in range(len(SIZES)):
        for mode in RULES:
            a = groups[i, mode][0]
            b = groups[i, "unit"][0]
            demand(
                a["logdet"] == b["logdet"]
                and a["rank"] == b["rank"]
                and a["relative"] == b["relative"]
            )
        for j in (1, 2):
            a = groups[i, "center"][j]
            b = groups[i, "hybrid"][j]
            demand(a["logdet"] == b["logdet"] and a["relative"] == b["relative"])


def aggregate(groups):
    summary = []
    paired = []
    threshold = []
    for (i, key), values in groups.items():
        n, k = SIZES[i]
        for goal in TARGETS:
            p = next((v for v in values if v["relative"] < goal), None)
            threshold.append(
                dict(
                    index=i,
                    levels=n,
                    width=k,
                    method=key,
                    goal=goal,
                    reached=int(p is not None),
                    at=None if p is None else int(p["iteration"]),
                    seconds=None if p is None else p["wall"],
                    final=values[-1]["relative"],
                    best=values[-1]["best"],
                    total=values[-1]["wall"],
                )
            )
    for group in ("deep", "short", "all"):
        ix = [
            i
            for i, (n, _) in enumerate(SIZES)
            if group == "all" or (group == "deep") == (n in DEEP)
        ]
        for it in (2, 4, 8, 16, 32):
            records_by_rule = {}
            for key in RULES:
                block = [groups[i, key][it] for i in ix]
                a = np.array([x["relative"] for x in block])
                b = np.array([x["wall"] for x in block])
                summary.append(
                    dict(
                        group=group,
                        method=key,
                        iteration=it,
                        n=len(ix),
                        median=np.median(a),
                        worst=a.max(),
                        passes=np.sum(a < 1.10),
                        best=np.median([x["best"] for x in block]),
                        accepted=int(sum(x["accepted"] for x in block)),
                        invalid=int(sum(x["invalid"] for x in block)),
                        seconds=b.sum(),
                    )
                )
                records_by_rule[key] = (a, b)
            for key in ("exp", "hybrid"):
                a, t = records_by_rule[key]
                for ctrl in ("unit", "center", "exp"):
                    if ctrl == key:
                        continue
                    v, w = records_by_rule[ctrl]
                    live = a > 1 + 1e-8
                    ratio = np.maximum(0, v[live] - 1) / (a[live] - 1)
                    excess = float(np.median(ratio)) if len(ratio) else None
                    wins = int(np.sum(v - a > 1e-8))
                    order = [
                        i
                        for i in ix
                        if max(groups[i, key][it]["best"], groups[i, ctrl][it]["best"]) < 1.05
                    ]

                    def times(method, order=order, it=it):
                        return sum(
                            next(
                                z["wall"]
                                for z in groups[i, method][: it + 1]
                                if z["relative"] < 1.05
                            )
                            for i in order
                        )

                    paired.append(
                        dict(
                            group=group,
                            method=key,
                            control=ctrl,
                            iteration=it,
                            n=len(ix),
                            wins=wins,
                            losses=int(np.sum(v - a < -1e-8)),
                            factors=len(ratio),
                            relative_ratio=np.median(v / a),
                            excess_ratio=excess,
                            time_ratio=w.sum() / t.sum(),
                            both105=len(order),
                            speed105=times(ctrl) / times(key) if order else None,
                            passes=int(wins == len(ix) and len(ratio) == len(ix) and excess >= 2),
                        )
                    )
    return summary, paired, threshold


def run(verify):
    check_seals(
        "REDWOOD-PLAN",
        "REDWOOD-CORE",
        "REDWOOD-CHECK",
        "REDWOOD-REPLAY",
        "REDWOOD-SCALE",
        "REDWOOD-REPORT-CODE",
        "JUNIPER-RUN-CODE",
        "JUNIPER-REPORT-CODE",
    )
    replay = list(records("redwood_replay"))
    failures = Counter((r["method"], r["reason"]) for r in replay if int(r["bad"]))
    print("original failures", failures)
    groups = series(records("redwood_scale"))
    matches(groups, replay)
    blocks = aggregate(groups)
    for key, rows in zip(("summary", "paired", "threshold"), blocks, strict=True):
        name = "redwood_" + key
        if verify:
            demand(
                list(records(name))
                == [{k: str(v) if v is not None else "" for k, v in row.items()} for row in rows]
            )
        else:
            write(name, rows)
    for row in blocks[1]:
        if row["group"] == "deep" and row["iteration"] == 16 and row["method"] == "exp":
            print(row)


if __name__ == "__main__":
    demand(len(sys.argv) == 2 and sys.argv[1] in ("verify", "export"))
    run(sys.argv[1] == "verify")
