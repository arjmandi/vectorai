"""Reproduce the QuALITY comparisons with numpy and public story totals alone."""

import csv
import gzip
import hashlib
import math
from collections import defaultdict
from pathlib import Path

from src.horizon_stats import buy, hull, primary

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results"
INTS = frozenset(
    "article ask n hard_n correct hard_correct same mac bytes fixed lost exits decisions skipped depth ops".split()
)
FLOATS = frozenset("serve bill kl nll tv regret debit".split())


def require(test, label):
    if not test:
        raise ArithmeticError(label)


def rows(key):
    suffix = ".csv.gz" if key == "replay" else ".csv"
    name = FOLDER / ("folio_horizon_" + key + suffix)
    with (gzip.open if key == "replay" else open)(name, "rt", newline="") as s:
        yield from csv.DictReader(s)


def numbers(row):
    d = dict(row)
    for k in INTS.intersection(row):
        d[k] = int(row[k])
    for k in FLOATS.intersection(row):
        d[k] = float(row[k])
        require(math.isfinite(d[k]), k)
    return d


def check(record, actual, strict=False):
    if strict:
        require(record.keys() == actual.keys(), "Columns")
    for k, t in actual.items():
        v = record[k]
        if isinstance(t, str):
            require(t == v, k)
        elif isinstance(t, int):
            require(t == int(v), k)
        else:
            require(math.isclose(float(t), float(v), abs_tol=1e-10, rel_tol=1e-12), k)


def table(name, data):
    n = 0
    for v, d in zip(rows(name), data, strict=True):
        check(v, d, True)
        n += 1
    require(n > 0, name)
    print(name, n, flush=True)


def sum_reader(block):
    require(sorted(x["article"] for x in block) == list(range(86)), "Article inventory")
    for x in block:
        require(
            0 <= x["hard_correct"] <= min(x["hard_n"], x["correct"]) <= x["n"]
            and 0 <= x["same"] <= x["n"]
            and x["bill"] > 0
            and x["serve"] > 0
            and x["mac"] > 0,
            "Per-story counts",
        )
    v = {
        k: sum(r[k] for r in block)
        for k in (
            "n",
            "hard_n",
            "same",
            "correct",
            "hard_correct",
            "mac",
            "bytes",
            "depth",
            "exits",
            "decisions",
            "skipped",
            "serve",
        )
    }
    n = v["n"]
    require(n == 1552 and v["hard_n"] == 873, "Evaluation sample")
    v["mean_depth"] = v.pop("depth") / n
    v.update(
        books=len(block),
        accuracy=v["correct"] / n,
        hard=v["hard_correct"] / v["hard_n"],
        agreement=v["same"] / n,
        repaired=sum(r["fixed"] for r in block),
        harmed=sum(r["lost"] for r in block),
        mean_mb=v["bytes"] / len(block) * 1e-6,
        build=sum(x["bill"] for x in block),
        story_accuracy=sum(r["correct"] / r["n"] for r in block) / len(block),
        story_agreement=sum(r["same"] / r["n"] for r in block) / len(block),
        **{k: sum(r[k] for r in block) / n for k in ("kl", "nll", "tv", "regret")},
    )
    v["wall"] = v["build"] + v["serve"]
    return v


def summary(data):
    groups = defaultdict(list)
    for d in data:
        groups[d["name"]].append(d)
    totals = {k: sum_reader(v) for k, v in groups.items()}
    require(len(totals) == 32, "Readers")
    native = totals["native"]
    for v in totals.values():
        require(v["correct"] - native["correct"] == v["repaired"] - v["harmed"], "Gains")
        v.update(
            total_ratio=native["wall"] / v["wall"],
            read_ratio=native["serve"] / v["serve"],
            mac_ratio=native["mac"] / v["mac"],
            ratio=native["bytes"] / v["bytes"],
        )
    for row, name in zip(rows("summary"), sorted(totals), strict=True):
        check(row, dict(name=name, **totals[name]))
    return totals


def movements():
    groups = defaultdict(list)
    for r in rows("moves"):
        key = r["small"], r["large"], r["goal"]
        for p in ("", "hard_"):
            a, b, u, v, t = (
                int(r[p + x]) for x in ("before", "after", "gained", "lost", "changed")
            )
            require(b - a == u - v and t >= u + v, "Unbalanced transition")
        groups[key].append(r)
    require(len(groups) == 12, "Directed movements")
    for h in rows("levels"):
        r = groups.pop((h["small"], h["large"], h["goal"]))
        require(sorted(int(v["article"]) for v in r) == list(range(86)), "Missing transition")
        check(
            h,
            dict(
                stories=len(r),
                **{
                    k: sum(int(d[k]) for d in r)
                    for k in r[0]
                    if k not in ("article", "small", "large", "goal")
                },
            ),
        )
    require(not groups, "Missing summary")


def fixed_records():
    groups = defaultdict(list)
    for t in rows("replay"):
        groups[t["name"]].append(t)
    require(len(groups) == 646, "All replayed policies")
    fixed = {}
    for p in rows("policy"):
        name = p["name"]
        seq = groups.pop(name)
        require(sorted(int(r["article"]) for r in seq) == list(range(86)), "Incomplete replay")
        d = {
            k: sum(int(r[k]) for r in seq)
            for k in (
                "n",
                "changed",
                "exits",
                "ops",
                "depth",
                "same",
                "correct",
                "hard_correct",
                "hard_n",
            )
        }
        require(
            d["n"] == 1552 and d["hard_n"] == 873 and d["n"] - d["changed"] == d["same"],
            "Policy observations",
        )
        check(p, d)
        if p["kind"] == "stop":
            fixed[name] = [numbers(v) for v in seq]
    require(not groups and len(fixed) == 58, "Fixed competition")
    return fixed


def competition(fixed, totals):
    for axis, field, size in (
        ("accuracy", "correct", "n"),
        ("hard", "hard_correct", "hard_n"),
        ("agreement", "same", "n"),
    ):
        curve = hull(
            (sum(r["ops"] for r in seq), sum(r[field] for r in seq), name)
            for name, seq in fixed.items()
        )
        voters = set()
        for d in rows("static"):
            method = d["name"]
            q = totals[method]
            w = buy(curve, q["mac"])
            check(
                d,
                {
                    axis + "_left": w.left,
                    axis + "_right": w.right,
                    axis + "_weight": w.weight,
                    axis + "_static": w.success / q[size],
                    axis + "_gain": (q[field] - w.success) / q[size],
                },
            )
            voters.add(method)
        require(voters == {"v_change", "v_raw", "v_order", "v_relax"}, "Missing timed policy")


def main():
    for key in ("HORIZON-PANEL", "HORIZON-RESULTS"):
        for line in (ROOT / (key + ".sha256")).read_text().splitlines():
            h, name = line.split("  ", 1)
            require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == h, name)
    data = list(map(numbers, rows("frames")))
    totals = summary(data)
    movements()
    fixed = fixed_records()
    competition(fixed, totals)
    print("verified", len(totals), "readers and", len(fixed), "fixed alternatives", flush=True)
    stats, mix, detail = primary(data, [t for v in fixed.values() for t in v], 86)
    table("contrasts", stats)
    table("mixtures", mix)
    table("intervals", detail)


if __name__ == "__main__":
    main()
