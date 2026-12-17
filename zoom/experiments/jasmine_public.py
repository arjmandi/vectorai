"""Verify every continuous worst-case bound with Python integers alone."""

import csv
import json
import sys
from pathlib import Path

from src.jasmine_verify import UNIT, D, bounds, check

SAVE = Path(__file__).resolve().parents[1] / "results"
CERT = SAVE / "jasmine_certificate.json"
LIMITS = (100, 10000, 10**8, 10**12)
COUNTS = (0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
RULES = ("best", "log", "odds", "visibility", "power", "elliptic")
TOL = (2, 4, 6)
FILES = ("jasmine_risk", "jasmine_minimum")


def verify(data):
    check(set(data) == {"D", "unit", "cases"} and data["D"] == D and data["unit"] == UNIT)
    bank = {}
    logs = []
    for r in data["cases"]:
        check(set(r) == {"m", "method", "r", "nodes", "brackets"})
        m, method, n = r["m"], r["method"], r["r"]
        key = m, method, n
        check(m in LIMITS and method in RULES and key not in bank and type(n) is int and n >= 0)
        power = n if method == "power" else 0
        nodes = r["nodes"]
        check(len(nodes) + power == n)
        lo, actual, hi = bounds(m, nodes, r["brackets"], power)
        if method == "best":
            check(0 < lo and hi * 10**9 <= lo * (10**9 + 1))
        bank[key] = lo, actual, hi
        logs.append(
            dict(
                m=m,
                method=method,
                additional=n,
                total=n + 1,
                risk_low=actual / UNIT,
                risk_high=hi / UNIT,
                all_designs_lower=lo / UNIT if method == "best" else "",
                relative_gap=(hi - lo) / lo if method == "best" else "",
                low_scaled=actual,
                high_scaled=hi,
                global_scaled=lo if method == "best" else "",
            )
        )
    for m in LIMITS:
        for n in COUNTS:
            for name in RULES:
                check((m, name, n) in bank)
                if name in ("log", "odds", "visibility", "elliptic"):
                    check(bank[m, "best", n][0] <= bank[m, name, n][2])
    more = []
    for m in LIMITS:
        for k in TOL:
            target = UNIT // 10**k
            r = dict(m=m, digits=k)
            for name in ("best", "power"):
                feasible = [
                    n
                    for (floor, how, n), (_, _, hi) in bank.items()
                    if floor == m and how == name and hi <= target
                ]
                check(bool(feasible))
                n = min(feasible)
                check(n > 0 and (m, name, n - 1) in bank)
                prior = bank[m, name, n - 1][0]
                current = bank[m, name, n][2]
                check(prior > target >= current)
                r[name] = n + 1
                r[name + "_above"] = prior / UNIT
                r[name + "_at"] = current / UNIT
            r["ratio"] = r["power"] / r["best"]
            more.append(r)
    return logs, more


def run(step):
    check(step in ("export", "verify"))
    expected = verify(json.loads(CERT.read_bytes()))
    for name, rows in zip(FILES, expected, strict=True):
        target = SAVE / (name + ".csv")
        if step == "export":
            with target.open("x", newline="") as out:
                w = csv.DictWriter(out, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
        with target.open() as inp:
            restored = list(csv.DictReader(inp))
        check(restored == [{k: str(v) for k, v in x.items()} for x in rows])
        print(name, len(rows), "checked")
    for r in expected[-1]:
        print(r["m"], r["digits"], r["best"], r["power"])


if __name__ == "__main__":
    run(sys.argv[1])
