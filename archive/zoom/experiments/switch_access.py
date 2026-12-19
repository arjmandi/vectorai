"""Locate the missing-source bottleneck on the closed SWITCH deliveries."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.sumac import MODES
from src.switch import archive, publish
from src.switch_access import aggregates, classes, examine, extra, opened, summary
from src.switch_limit import pointwise
from src.switch_support import (
    extra_alternatives,
    name,
    partitions,
    population,
    possible,
)
from src.velocity_store import check_seals

from .switch_paths import read
from .switch_support import PINS as SUPPORT

PINS = (
    *SUPPORT,
    "SWITCH-SUPPORT-ARTICLES",
    "SWITCH-SUPPORT-RESULTS",
    "SWITCH-ACCESS-PLAN",
    "SWITCH-ACCESS-CODE",
)


def measure(support, limit):
    from src.cashew import load
    from src.cashew_audit import inspect
    from src.cashew_grade import select, value, words
    from src.macadamia_time import ALL_EIGHT
    from src.macadamia_time_audit import inventory
    from src.macadamia_time_audit import read as live
    from src.switch import BUDGET, packet

    from .common import score, tokens
    from .macadamia_time_grade import context

    docs, asks = load("check")
    data, index, mask, cluster = context()
    check(list(data.docs) == docs and [data.queries[j] for j in index] == asks)
    group = partitions(mask["late"], mask["hard"])
    n = len(index)
    ids = packet("solve", 0)["ids"]
    gold = ids == data.labels[index, None]
    hard = mask["hard"]
    check(
        np.array_equal(gold.any(1), mask["given"])
        and np.array_equal(gold[:, 3:].any(1), mask["late"])
    )
    trials = inventory("check", docs, asks, load("pilot"))
    paid = {}
    out = {}

    def evaluate(x, active):
        i, j = np.nonzero(active)
        pos = x[i, j, :2].astype(int)
        check(np.array_equal(pos, x[i, j, :2]))
        loc = words(np.column_stack((ids[i, j], pos)), docs)
        answer = np.zeros((n, 8, 2))
        answer[i, j] = value(loc, data, index[i], {k: mask[k][i] for k in ("late", "hard")}, score)[
            :, :2
        ]
        check(np.array_equal(answer[:, :, 1], gold & active))
        return answer

    def audit(mode, tier, r, mat):
        check(np.array_equal(population(cluster, group, mat[:, :2]), support[name(mode, tier, r)]))

    for rep in (1, 2):
        r, _ = trials[rep, ALL_EIGHT]
        z = live("check", ALL_EIGHT, rep, r)
        check(np.array_equal(ids, z["ids"]) and int(r["calls"]) == n * 8)
        paid[rep] = evaluate(z["paid"], np.ones_like(gold))
        audit("eight", "delivered", rep, paid[rep][np.arange(n), z["response"][:, 5]])

    for mode in MODES:
        z = packet(mode, 0)
        inspect(z, docs, asks, tokens, BUDGET)
        p = z["credit"] > 0
        check(np.array_equal(z["ids"], ids) and np.array_equal(opened(z["order"], z["depth"]), p))
        check(p.sum() == BUDGET and np.array_equal(z["offers"][p.any(1)], z["price"][p.any(1), 0]))
        e = packet(mode, 0, True)
        seen = np.arange(8) < z["depth"][:, None]
        check(
            np.array_equal(e["order"][seen], z["order"][seen])
            and np.array_equal(e["raw"][p], z["raw"][p])
        )
        seq = []
        for tick in range(z["depth"].max() + 1):
            _, where = select(z, e, np.minimum(tick, z["depth"]))
            loc = words(where, docs)
            seq.append(value(loc, data, index, mask, score)[:, :4])
        check(np.array_equal(loc, z["tags"][:, :3]))
        terminal = np.stack(seq, axis=1)
        amt, old = pointwise(terminal, z["depth"])
        retained = opened(z["order"], amt)
        check(not (retained & ~p).any())
        zero = np.zeros(n, bool)
        prior = aggregates(cluster, group, old[:, :2], amt, zero, zero, old[:, :2])
        check(np.max(abs(prior[:, :6] - limit[mode + "_per_question"])) < 1e-8)
        prefix, available = possible(
            terminal[:, 0, :2], terminal[:, :, :2], evaluate(z["raw"], p), z["depth"], p
        )
        for tag, x in (
            ("chosen", old),
            ("delivered", seq[-1]),
            ("terminal", prefix),
            ("purchased", available),
        ):
            audit(mode, tag, 0, x)
        for rep in (1, 2):
            all_alt = extra_alternatives(available, p, paid[rep], hard)
            for tag, x in all_alt.items():
                audit(mode, tag, rep, x)
            gap = all_alt["all"][:, 0] > available[:, 0]
            out[name(mode, "stages", rep)] = classes(p, gold, group, gap)
            out[name(mode, "coverage", rep)] = examine(z["offers"], z["p"], (hard, gap, gap & hard))
            added, changed, result, _ = extra(old[:, :2], retained, gold, hard, paid[rep])
            out[name(mode, "choice", rep)] = aggregates(
                cluster, group, result, amt, added, changed, old[:, :2]
            )
            _, _, _, cap = extra(available, p, gold, hard, paid[rep])
            out[name(mode, "upper", rep)] = population(cluster, group, cap)
    return out


def run(stage, mode):
    check_seals(*PINS)
    check(mode in ("export", "verify") and stage in ("measure", "report"))
    export = mode == "export"
    support = read("switch_support_articles")
    limit = read("switch_limit_runs")
    if stage == "measure":
        if not export:
            check_seals("SWITCH-ACCESS-ARTICLES")
        data = measure(support, limit)
        archive("switch_access_articles", data, export, RESULTS)
        print(mode, len(data))
    else:
        check_seals("SWITCH-ACCESS-ARTICLES")
        if not export:
            check_seals("SWITCH-ACCESS-RESULTS")
        tables = summary(read("switch_access_articles"), support, limit, read("cashew_draws"))
        for k, v in tables.items():
            publish("access_" + k, v, export)
            print(k, mode, len(v))


if __name__ == "__main__":
    run(*sys.argv[1:])
