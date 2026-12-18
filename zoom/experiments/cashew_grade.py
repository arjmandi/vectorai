"""Grade only after all fresh runs and additional audit requests have been sealed."""

import sys

import numpy as np

from src import cashew_queue, mango, pecan_complete, quince
from src.cashew import load
from src.cashew_audit import inspect
from src.cashew_grade import Panel, replay, scores
from src.cashew_queue import CASES, ORDER, code
from src.data import RESULTS
from src.guten import check
from src.pecan import MAIN
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .ash_grade import sets
from .ash_read import population
from .cashew_drift import previous
from .common import score, tokens, write
from .guava import prior
from .mint_grade import fixed_panel, prepare
from .sundew_price import reopen as price


def controls(stage, cluster):
    d = prior(stage)
    before = prepare(stage, d["limit"])
    check(np.array_equal(before.book.cluster, cluster))
    w, count, best, anchor, limits = fixed_panel(stage, before, d["fixed"])
    check(
        table("mint_" + stage + "_costs") == [{k: str(v) for k, v in row.items()} for row in limits]
    )
    archive = price(stage)
    check(np.array_equal(count, archive["counts"]))
    rate = archive["programs"][:, :2, 19]
    valid = archive["valid"]
    check(np.array_equal(valid, (count > 0).all(1)))
    for i, t in enumerate((0.0, 0.01)):
        (x,) = set(float(r["upper"]) for r in limits if float(r["tolerance"]) == t)
        check(abs(rate[0, i] - x) < 1.0e-9)
    ref = (w @ anchor[:, :4]) / np.where(count > 0, count, np.nan)
    return Panel(count, best, ref, rate, valid)


def consistency(records):
    """Report every pair. Do not equate purchase sets with the replies at shared sites."""
    rows = []
    for h, (b, s) in enumerate(CASES):
        a = records[b, s]
        for k, r in CASES[h + 1 :]:
            u = records[k, r]
            common = (a["credit"] > 0) & (u["credit"] > 0) & (a["ids"] == u["ids"])
            for part in ("live", "extended"):
                if part == "live":
                    mask = common & a["live"] & u["live"]
                else:
                    mask = common
                x = a["raw"][mask]
                y = u["raw"][mask]
                err = np.abs(x - y)
                rows.append(
                    dict(
                        left=b,
                        left_shuffle=s,
                        right=k,
                        right_shuffle=r,
                        part=part,
                        overlapping=int(mask.sum()),
                        score_changes=int((x[:, 2:] != y[:, 2:]).any(1).sum()),
                        position_changes=int((x[:, :2] != y[:, :2]).any(1).sum()),
                        peak_changes=int((a["peak"][mask] != u["peak"][mask]).sum()),
                        max_abs=float(err[:, 2:].max(initial=0)),
                        max_peak=float(np.abs(a["peak"][mask] - u["peak"][mask]).max(initial=0)),
                    )
                )
    return rows


def capture():
    docs, asks = load("check")
    cluster = pecan_complete.groups(asks)
    data, index = population("check")
    check(docs == list(data.docs) and asks == [data.queries[j] for j in index])
    d = mango.reopen("check")
    q = quince.reopen("check")
    mask = sets(d["ids"] == data.labels[index, None], q["opening"])
    check(
        np.array_equal(index, d["item"])
        and int(mask["late"].sum()) == 77
        and int(mask["hard"].sum()) == 27
    )
    study = controls("check", cluster)
    print("verified 131316 fixed policies", flush=True)
    records = {}
    drift = []
    summary = []
    paired = []
    joint = []
    stats = dict(
        count=study.count,
        envelope=study.envelope,
        reference=study.reference,
        price=study.price,
        valid=study.valid,
    )
    for b in ORDER:
        draws = pecan_complete.panel(cluster, b)
        tally = np.column_stack(
            [
                np.bincount(cluster[part], minlength=48)
                for part in (
                    np.ones(len(index), bool),
                    np.ones(len(index), bool),
                    mask["late"],
                    mask["hard"],
                )
            ]
        )
        check(np.array_equal(draws.weight @ tally, study.count))
        pair = []
        for s in (0, 1):
            z = cashew_queue.reopen(b, s)
            e = pecan_complete.reopen(b, s)
            inspect(z, docs, asks, tokens, b)
            check(int(e["depth"].sum()) == b + len(e["asked"]))
            check(np.array_equal(pecan_complete.groups(asks), cluster))
            y = scores(z, e, data, index, mask, score)
            out = replay(z, e, y, draws)
            pair.append(out)
            # Replay diagnostics are independent of labels. Shuffle all first bids
            # back before comparing the encoder effect to the archived input.
            perm = cashew_queue.permutation(len(index), s)
            restored = dict(z, offers=z["offers"][np.argsort(perm)])
            report = previous("check", docs, asks, restored)
            drift.extend(dict(allowance=b, shuffle=s, **row) for row in report)
            records[b, s] = dict(e, ids=z["ids"], live=z["credit"] > 0)
            for k, v in zip(("metrics", "bill", "changed"), out, strict=True):
                stats[k + "_" + code(b, s)] = v
        x, y, h = study.summary(b, *pair)
        summary.append(x)
        paired.extend(y)
        joint.extend(h)
        print(x, flush=True)
    return stats, dict(
        scores=summary, paired=paired, joint=joint, drift=drift, consistency=consistency(records)
    )


def reports(stats):
    study = Panel(*(stats[k] for k in ("count", "envelope", "reference", "price", "valid")))
    out = dict(scores=[], paired=[], joint=[])
    for b in ORDER:
        pair = [
            tuple(stats[k + "_" + code(b, s)] for k in ("metrics", "bill", "changed"))
            for s in (0, 1)
        ]
        x, y, h = study.summary(b, *pair)
        out["scores"].append(x)
        out["paired"].extend(y)
        out["joint"].extend(h)
    check(out["scores"][0]["allowance"] == MAIN)
    return out


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "CASHEW-CHECK-PLAN",
        "CASHEW-GRADE-PLAN",
        "CASHEW-CHECK-CORE",
        "CASHEW-DRIFT-CODE",
        "CASHEW-GRADE-CORE",
        "CASHEW-GRADE-CODE",
        "PECAN-LIVE-CORE",
        "MINT-CHECK-GRADED",
        "SUNDEW-CHECK-PRICES",
        "MINT-GRADE-CODE",
        "CHERRY-CHECK-GRADED",
        *[
            prefix + code(b, s).replace("_", "-")
            for prefix in ("PECAN-LIVE-", "CASHEW-CHECK-")
            for b, s in CASES
        ],
    )
    export = act == "export"
    if not export:
        check_seals("CASHEW-GRADED")
    path = RESULTS / "cashew_draws.npz"
    if act == "replay":
        tables = {}
    else:
        stats, tables = capture()
        check(export or path.exists())
        save(path, stats)
    with np.load(path) as a:
        computed = reports(dict(a))
    for k, out in computed.items():
        check(k not in tables or out == tables[k])
        tables[k] = out
    for k, rows in tables.items():
        name = "cashew_" + k
        if export:
            write(name, rows)
        check(table(name) == [{k: str(v) for k, v in row.items()} for row in rows])
        print(act, name, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
