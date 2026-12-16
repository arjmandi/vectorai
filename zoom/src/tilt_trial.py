"""Frozen comparisons after selecting on design data. Only acquisitions and answer codes."""

from dataclasses import replace
from time import perf_counter

import numpy as np

from .beacon import require
from .beacon_field import PRICES, SIZE, ordered
from .beacon_search import STATIC
from .crossing import DEPTH, MAIN
from .tilt import ANCHOR, FAMILIES, FEES, GATES, GOALS, PRIMARY, SLOPES, Policy, access, family
from .verdict_policy import NEW

NAMES = (*(family(*k) + "_" + goal for k in FAMILIES for goal in GOALS),)
SAME = "same_integral"
MATCH = (*("same_" + g for g in GATES), "no_bonus", "half_bonus", "one_bonus", "two_bonus")
RANKS = (*STATIC, "priority")
FIXED = tuple(f"tilt_{k}_{j}" for k in RANKS for j in range(9))
KNOWN = (MAIN, *DEPTH, *NEW)
ORDER = (*NAMES, *MATCH, *KNOWN, *FIXED)
EXPANDED = (*DEPTH, *NEW, *FIXED)


def plan(rows):
    rules = {}
    for f, row in zip(NAMES, rows, strict=True):
        r = Policy(**{k: row[k] for k in Policy.__dataclass_fields__}).checked()
        require(
            f == row["family"] + "_" + row["tag"]
            and FEES[r.start] == row["opening"]
            and PRICES[r.step] == row["fee"]
            and SLOPES[r.tilt] == row["bonus"]
            and row["fallback"]
            == int(not row["met"] and row["tag"] in ("guard", "point", "tokens"))
            and (row["offset"] or r.tilt == 0)
            and (
                row["family"].startswith(r.clock + "_")
                or ((r.clock, r.u, r.v) == ANCHOR and row["family"].startswith("old_"))
            ),
            "Wrong selected threshold",
        )
        rules[f] = None if row["fallback"] else r
    base = rules[PRIMARY] or rules["old_integral_tilt_point"] or rules["old_integral_tilt_cap"]
    require(base is not None, "No valid diagnosis")
    for g in GATES:
        rules["same_" + g] = replace(
            base, gate=g, start=0 if g == "start" else base.start
        ).checked()
    for name, value in zip(MATCH[-4:], (0, 4, 8, 16), strict=True):
        rules[name] = replace(base, tilt=value).checked()
    require(
        tuple(rules) == NAMES + MATCH and ORDER[0] == PRIMARY and len(ORDER) == len(set(ORDER)),
        "Missing or duplicate reader",
    )
    return rules


def serve(panel, x, rules, raw, known):
    answers = {}
    log = []
    computed = {}

    def add(name, a, elapsed, origin):
        require(name not in answers, "Repeated name")
        answers[name] = a.checked(x.y)
        log.append(dict(**a.summary(panel, name, elapsed), obtained=origin))

    for name, r in rules.items():
        if r is None:
            add(name, known["retrieval_8"], 0.0, "fallback")
        elif r in computed:
            add(name, answers[computed[r]], 0.0, computed[r])
        else:
            start = perf_counter()
            a = access(x, r, raw)
            add(name, a, perf_counter() - start, "run")
            computed[r] = name
    for name in KNOWN:
        add(name, known[name], 0.0, "archive")
    base = rules[SAME]
    for k in RANKS:
        rank = None if k == "priority" else ordered(x.y, x.est, k)
        for j in range(9):
            start = perf_counter()
            a = access(x, base, raw, count=j, rank=rank)
            add(f"tilt_{k}_{j}", a, perf_counter() - start, "run")
    for k in MATCH[-4:]:
        require(
            np.array_equal(answers[k].act.trace, answers[SAME].act.trace),
            "Terminal adjustment changed acquisitions",
        )
    require(tuple(answers) == ORDER, "Missing acquisition")
    for k in EXPANDED:
        require((SIZE[answers[k].act.mask] == int(k[-1])).all(), "Incorrect fixed depth")
    return answers, log
