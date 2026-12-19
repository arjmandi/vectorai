"""Open labels only after both passes and additional sensitivity checks are sealed."""

import sys

import numpy as np

from src import cashew_queue, mango, pecan_complete, quince
from src.cashew import load
from src.cashew_audit import inspect
from src.cashew_grade import replay, scores
from src.data import RESULTS
from src.guten import check
from src.sumac_data import table
from src.switch import BUDGET, CASES, KEYS, STUDY, archive, key, movement, order, packet, publish
from src.switch_grade import COMPONENTS, reports
from src.velocity_store import check_seals

from .ash_grade import sets
from .ash_read import population
from .common import score, tokens


def clocks(m, s):
    row = dict(mode=m, shuffle=s)
    blob = key(m, s)
    for k in ("service", "audit"):
        stem = STUDY + k + "_" + blob
        (truth,) = table(stem)
        clocks = []
        for rep in (1, 2):
            (c,) = table(stem + "_clock" + str(rep))
            check(int(c["slot"]) == order(rep).index((m, s)) and c["sha"] == truth["sha"])
            check(c["stage"] == k and c["mode"] == m and int(c["shuffle"]) == s)
            t = float(c["outer"])
            check(t > 0)
            row[k + str(rep)] = t
            clocks.append(c)
        fields = (
            (
                "outer",
                "setup",
                "proposal",
                "sumac",
                "search",
                "paid",
                "queue",
                "formatting",
                "assets",
                "service",
            )
            if k == "service"
            else ("outer", "additional")
        )
        for field in fields:
            row[k + "_" + field] = np.mean([float(r[field]) for r in clocks])
        for field in (
            ("index_bytes", "reads", "paid_pieces", "paid_padded", "pieces", "first", "delivered")
            if k == "service"
            else ("calls", "pieces")
        ):
            check(clocks[0][field] == clocks[1][field])
            row[k + "_" + field] = int(clocks[0][field])
    return row


def capture(ref):
    docs, asks = load("check")
    cluster = pecan_complete.groups(asks)
    data, ix = population("check")
    check(docs == list(data.docs) and asks == [data.queries[j] for j in ix])
    d = mango.reopen("check")
    q = quince.reopen("check")
    mask = sets(d["ids"] == data.labels[ix, None], q["opening"])
    check(np.array_equal(d["item"], ix))
    tally = np.column_stack(
        [
            np.bincount(cluster[p], minlength=48)
            for p in (np.ones(len(ix), bool), np.ones(len(ix), bool), mask["late"], mask["hard"])
        ]
    )
    draws = pecan_complete.panel(cluster, BUDGET)
    check(
        np.array_equal(draws.weight @ tally, ref["count"])
        and tuple(ref["count"][0]) == (2048, 2048, 77, 27)
    )
    stats = {}
    movement_rows = []
    for m, s in CASES:
        z = packet(m, s)
        e = packet(m, s, True)
        inspect(z, docs, asks, tokens, BUDGET)
        pecan_complete.certify(z, e, draws)
        main = packet(m, 0)
        check(all(np.array_equal(main[k], z[k]) for k in (*KEYS, "score", "choices", "endpoints")))
        alt = cashew_queue.reopen(BUDGET, s) if m == "solve" else packet("solve", s)
        movement_rows.append(
            dict(
                mode=m,
                versus="historical" if m == "solve" else "solve",
                shuffle=s,
                **movement(z, alt),
            )
        )
        y = scores(z, e, data, ix, mask, score)
        for f, v in zip(COMPONENTS, replay(z, e, y, draws), strict=True):
            stats[f + "_" + key(m, s)] = v
        print("verified", m, s, flush=True)
    return stats, movement_rows


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "SWITCH-PLAN",
        "SWITCH-LIVE",
        "SWITCH-SERVED",
        "SWITCH-FIT",
        "SWITCH-AUDITED",
        "SWITCH-GRADE",
        "CASHEW-GRADED",
        "CASHEW-GRADE-CORE",
    )
    if act != "export":
        check_seals("SWITCH-RESULTS")
    with np.load(RESULTS / "cashew_draws.npz") as prev:
        ref = dict(prev)
    if act == "replay":
        with np.load(RESULTS / "switch_draws.npz") as z:
            stats = dict(z)
    else:
        stats, changes = capture(ref)
        archive("switch_draws", stats, act == "export", RESULTS)
        publish("movement", changes, act == "export")
    rows = reports(ref, stats)
    rows["time"] = [clocks(m, s) for m, s in CASES]
    for k, v in rows.items():
        publish(k, v, act == "export")
    print(act, len(stats), len(rows["effects"]), rows["effects"][2])


if __name__ == "__main__":
    run(*sys.argv[1:])
