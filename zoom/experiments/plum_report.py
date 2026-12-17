"""Recheck decisions, rates and paired differences using article totals only."""

import sys

import numpy as np

from src.pine_data import receipt
from src.plum import BITS, READERS, RULES, TEMPERATURE
from src.rowan import check
from src.velocity_store import check_seals
from src.yew import SPLITS

from .common import write
from .plum_grade import KEYS, choose


def key(r):
    return r["reader"], r["rule"], float(r["temperature"]), int(r["bits"])


def verify(stage):
    root = "plum_" + stage
    raw = receipt(root + "_scores")
    lookup = {key(row): row for row in raw}
    n = len(READERS) * len(TEMPERATURE) * len(BITS)
    check(len(raw) == len(lookup) == n * len(RULES))
    law = {
        (r["reader"], float(r["temperature"]), int(r["bits"])): r for r in receipt(root + "_law")
    }
    check(len(law) == n)
    for (name, t, d), r in law.items():
        check(name in READERS and t in TEMPERATURE and d in BITS and r["stage"] == stage)
        check(
            0
            <= float(r["uniform"])
            <= float(r["cap"])
            <= float(r["length"])
            <= float(r["histogram"])
            <= 1
        )
        check(int(r["n"]) == 2048 and 0 <= float(r["variation"]) <= float(r["max_tv"]) <= 1)
        check(float(r["max_tv"]) <= (int(r["max_intervals"]) - 1) / (2 * (1 << d)) + 1e-10)
    m = int(raw[0]["articles"])
    data = {k: np.full((m, len(KEYS)), np.nan) for k in lookup}
    for row in receipt(root + "_articles"):
        k = key(row)
        a = int(row["article"])
        check(row["stage"] == stage and 0 <= a < m and np.isnan(data[k][a]).all())
        data[k][a] = [float(row[z]) for z in KEYS]
    base = next(iter(data.values()))
    for k, v in data.items():
        r = lookup[k]
        check(np.isfinite(v).all() and (v >= 0).all() and np.array_equal(base[:, :2], v[:, :2]))
        total = v.sum(0)
        check(int(r["n"]) == total[0] == 2048 and r["stage"] == stage and int(r["articles"]) == m)
        check(np.max(np.abs(total[1:] / total[0] - [float(r[z]) for z in KEYS[1:]])) < 1e-12)
        if k[1] == "endpoint":
            check(np.array_equal(v, data[k[0], "endpoint", TEMPERATURE[0], BITS[0]]))
    return lookup, data, law


def report(stage, choices):
    lookup, data, law = verify(stage)
    total = []
    pairs = []
    coarse = []
    m = len(next(iter(data.values())))
    seed = 6121707 + int(stage == "check")
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(m, [1 / m] * m, size=10000)
    den = draws @ next(iter(data.values()))[:, 0]
    check(den.min() > 0)

    def contrast(x, y, kind):
        r = dict(
            stage=stage,
            kind=kind,
            reader=x[0],
            rule=x[1],
            temperature=x[2],
            bits=x[3],
            control=y[1],
            control_temperature=y[2],
            control_bits=y[3],
            articles=m,
            seed=seed,
            draws=len(draws),
        )
        delta = data[x] - data[y]
        for metric in ("exact", "f1", "supported"):
            v = delta[:, KEYS.index(metric)]
            r[metric] = v.sum() / 2048
            r["lo_" + metric], r["hi_" + metric] = np.quantile(draws @ v / den, [0.025, 0.975])
        pairs.append(r)

    for reader in READERS:
        selected = {}
        for rule in RULES:
            t = choices[reader, rule]
            x = (reader, rule, t, BITS[0])
            selected[rule] = x
            for depth in BITS:
                k = (*x[:3], depth)
                row = lookup[k]
                measure = law[reader, t, depth]
                z = {**row, **measure}
                if depth == BITS[0]:
                    total.append(z)
                else:
                    coarse.append(z)
                    contrast(x, k, "resolution")
        for a, b in (
            ("word", "endpoint"),
            ("word", "position"),
            ("word", "bag"),
            ("position", "endpoint"),
            ("bag", "endpoint"),
        ):
            contrast(selected[a], selected[b], "decision")
    return total, pairs, coarse


def main(checking):
    check_seals("PLUM-CHOICE", "PLUM-SCORES", "PLUM-CORE", "PLUM-GRADE-CODE", "PLUM-REPORT-CODE")
    picked = choose(receipt("plum_tune_scores"))
    check(picked == receipt("plum_choice"))
    choices = {(r["reader"], r["rule"]): float(r["temperature"]) for r in picked}
    tables = {"plum_" + name: [] for name in ("summary", "paired", "coarse")}
    for stage in SPLITS:
        for output, rows in zip(tables.values(), report(stage, choices), strict=True):
            output.extend(rows)
    for name, rows in tables.items():
        if checking:
            check(receipt(name) == [{k: str(v) for k, v in row.items()} for row in rows])
        else:
            write(name, rows)
        print(name, len(rows))
    for r in tables["plum_paired"]:
        if r["stage"] == "check" and r["kind"] == "decision" and r["reader"] == "heat":
            print(r["rule"], r["control"], r["f1"], r["lo_f1"], r["hi_f1"])


if __name__ == "__main__":
    main({"verify": True, "report": False}[sys.argv[1]])
