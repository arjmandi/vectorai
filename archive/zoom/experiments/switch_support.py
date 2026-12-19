"""Exact source spans and answer ceilings available to a selector after purchase."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.sumac import MODES
from src.switch import archive, publish
from src.switch_limit import pointwise
from src.switch_support import (
    READERS,
    extra_alternatives,
    name,
    partitions,
    population,
    possible,
    summary,
)
from src.velocity_store import check_seals

from .switch_limit import LOCKS
from .switch_paths import read

PINS = (
    *LOCKS,
    "SWITCH-LIMIT-RUNS",
    "SWITCH-LIMIT-RESULTS",
    "MACADAMIA-TIME-CHECK",
    "MACADAMIA-TIME-CHECK-AUDIT",
    "MACADAMIA-TIME-GRADED",
    "MACADAMIA-TIME-AUDIT-CORE",
    "MACADAMIA-TIME-AUDIT-CODE",
    "SWITCH-SUPPORT-PLAN",
    "SWITCH-SUPPORT-CODE",
)


def measure():
    from src.cashew import load
    from src.cashew_audit import inspect
    from src.cashew_grade import select, value, words
    from src.macadamia_time import ALL_EIGHT
    from src.macadamia_time_audit import close, inventory, receipt
    from src.macadamia_time_audit import read as live
    from src.macadamia_time_grade import EIGHT
    from src.switch import BUDGET, packet

    from .common import score, tokens
    from .macadamia_time_grade import context

    docs, asks = load("check")
    data, index, mask, cluster = context()
    check(list(data.docs) == docs and [data.queries[j] for j in index] == asks)
    group = partitions(mask["late"], mask["hard"])
    n = len(index)
    base = packet("solve", 0)
    ids = base["ids"]
    counts = population(cluster, group, np.ones((n, 2)))[:, :, 0].astype(int)
    out = {"count": counts}
    paid = {}
    points = {}
    audit = []

    def aggregate(x):
        return population(cluster, group, x[:, :2])

    def quoted(x, opened):
        # Check only observed cells. Neither hidden nor audited replies enter the menu.
        i, j = np.nonzero(opened)
        z = x[i, j, :2].astype(int)
        check(np.array_equal(z, x[i, j, :2]))
        loc = words(np.column_stack((ids[i, j], z)), docs)
        vals = np.zeros((n, 8, 2))
        tags = np.zeros((n, 8, 3), int)
        vals[i, j] = value(
            loc, data, index[i], {"late": mask["late"][i], "hard": mask["hard"][i]}, score
        )[:, :2]
        tags[i, j] = loc
        return vals, tags

    # Both eight-read deliveries have independently recorded paid answers.
    eight = read("macadamia_time_articles")
    check(eight["names"][EIGHT] == ALL_EIGHT.key)
    trials = inventory("check", docs, asks, load("pilot"))
    for rep in (1, 2):
        r, m = trials[rep, ALL_EIGHT]
        z = live("check", ALL_EIGHT, rep, r)
        details, strings = receipt(z, ALL_EIGHT, docs, asks, tokens, m)
        for k, v in details.items():
            close(float(r[k]), float(v))
        check(int(r["calls"]) == n * 8 and len(strings) == n)
        check(np.array_equal(z["ids"], ids))
        paid[rep], points[rep] = quoted(z["paid"], np.ones_like(ids, bool))
        pos = z["response"][:, :3]
        check(np.array_equal(points[rep][np.arange(n), z["response"][:, 5]], pos))
        original = value(pos, data, index, mask, score)
        sums = np.zeros((48, 6))
        np.add.at(sums, cluster, original)
        check(np.max(abs(eight["scores"][:, EIGHT, rep - 1, :] - sums)) < 1.0e-8)
        out[name("eight", "delivered", rep)] = aggregate(original)

    prefix = {}
    available = {}
    call = {}
    for mode in MODES:
        z = packet(mode, 0)
        inspect(z, docs, asks, tokens, BUDGET)
        check(np.array_equal(z["ids"], ids))
        p = z["credit"] > 0
        check(p.sum() == BUDGET and np.array_equal(p.sum(1), z["depth"]))
        call[mode] = p
        basis = packet(mode, 0, True)
        check(np.array_equal(basis["raw"][p], z["raw"][p]))
        obs = np.arange(8) < z["depth"][:, None]
        check(np.array_equal(basis["order"][obs], z["order"][obs]))

        def lookup(level, z=z, basis=basis):
            _, where = select(z, basis, level)
            return words(where, docs)

        check(np.array_equal(lookup(z["depth"]), z["tags"][:, :3]))
        terminal = np.array(
            [
                value(lookup(np.minimum(k, z["depth"])), data, index, mask, score)[:, :4]
                for k in range(z["depth"].max() + 1)
            ]
        ).transpose(1, 0, 2)
        direct = value(z["tags"][:, :3], data, index, mask, score)
        check(np.array_equal(direct[:, :4], terminal[np.arange(n), z["depth"]]))
        out[name(mode, "delivered", 0)] = aggregate(direct)
        out[name(mode, "chosen", 0)] = aggregate(pointwise(terminal, z["depth"])[1])
        vals, tags = quoted(z["raw"], p)
        prefix[mode], available[mode] = possible(
            terminal[:, 0, :2], terminal[:, :, :2], vals, z["depth"], p
        )
        for rep in (1, 2):
            c = tags[p]
            d = points[rep][p]
            check(np.array_equal(c[:, 0], d[:, 0]))
            different = (c != d).any(1)
            word = sum(
                docs[a][u:v] != docs[a][left:right]
                for (a, u, v), (_, left, right) in zip(c, d, strict=True)
            )
            same = np.array_equal(vals[p, 1], paid[rep][p, 1])
            check(same)
            audit.append(
                dict(
                    mode=mode,
                    rep=rep,
                    common=len(c),
                    moved=int(different.sum()),
                    text=int(word),
                    f1=int((vals[p, 0] != paid[rep][p, 0]).sum()),
                    max_gap=float(np.max(abs(vals[p, 0] - paid[rep][p, 0]))),
                )
            )
    prefix["union"] = np.maximum.reduce(list(prefix.values()))
    available["union"] = np.maximum.reduce(list(available.values()))
    call["union"] = np.logical_or.reduce(list(call.values()))
    for mode in READERS:
        out[name(mode, "terminal", 0)] = aggregate(prefix[mode])
        out[name(mode, "purchased", 0)] = aggregate(available[mode])
        check((available[mode] >= prefix[mode]).all())
        for rep in (1, 2):
            steps = extra_alternatives(available[mode], call[mode], paid[rep], mask["hard"])
            for tag, x in steps.items():
                check((x >= available[mode]).all())
                out[name(mode, tag, rep)] = aggregate(x)
    return out, audit


def run(stage, mode):
    check_seals(*PINS)
    check(mode in ("export", "verify") and stage in ("measure", "report"))
    export = mode == "export"
    if stage == "measure":
        if not export:
            check_seals("SWITCH-SUPPORT-ARTICLES")
        data, audit = measure()
        archive("switch_support_articles", data, export, RESULTS)
        publish("support_checks", audit, export)
        print(mode, len(data), len(audit))
    else:
        check_seals("SWITCH-SUPPORT-ARTICLES")
        if not export:
            check_seals("SWITCH-SUPPORT-RESULTS")
        tables = summary(
            read("switch_support_articles"),
            read("cashew_draws"),
            read("switch_limit_runs"),
            read("switch_draws"),
        )
        for k, v in tables.items():
            publish("support_" + k, v, export)
            print(k, mode, len(v))


if __name__ == "__main__":
    run(*sys.argv[1:])
