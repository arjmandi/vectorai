"""Freeze the validation choices and especially strong fixed alternatives before timing."""

import json
import sys

from src.birch import BASE, METHODS
from src.data import RESULTS
from src.grove import SOURCE
from src.guten import check
from src.sparse_budget import INDEX
from src.velocity_store import check_seals

from .birch_report import RULES
from .birch_select import OUTPUT, choices, rank
from .common import write
from .reader_replay import records

OLD = "earlier"
TITLE = "birch_live_board"
LABELS = (*METHODS, OLD)


def key(a):
    return ".".join(a)


def mate(a):
    k, t = a
    if k.startswith("plain"):
        return ("dynamics" + k.removeprefix("plain"), t)
    if k.startswith("dynamics"):
        return ("plain" + k.removeprefix("dynamics"), t)
    return None


def predicted():
    data = records("birch_capture_work")

    def unit_price(mode):
        a = [r for r in data if r["mode"] == mode and r["split"] == "train"]
        check(len(a) == 24)
        return sum(float(r["seconds"]) for r in a) / sum(int(r["tokens"]) for r in a)

    return {k: unit_price(k) for k in METHODS}


def assemble():
    check_seals(
        "BIRCH-LIVE-PLAN",
        "BIRCH-BOARD-CODE",
        "BIRCH-CHOICE",
        "BIRCH-VIEWS-PLAN",
        "BIRCH-REPORT",
        "BIRCH-REPORT-CODE",
        "BIRCH-CAPTURE",
        "BIRCH-CODE",
        "BIRCH-SELECT-CODE",
    )
    settings, primary = choices()
    winners = json.loads(OUTPUT.read_bytes())["winners"]
    forecast = predicted()
    val = {}
    for rec in records("birch_validation"):
        if rec["selected"] != "1":
            continue
        row = {
            k: int(v) if k not in ("gap", "method", "mode", "family") else v for k, v in rec.items()
        }
        val[row["mode"], row["method"]] = row
    output = {
        (r["mode"] if r["mode"] in METHODS else OLD, r["method"]): r
        for r in records("birch_summary")
        if r["mode"] in (*METHODS, SOURCE)
    }
    fixed = {a: r for a, r in output.items() if a[0] in METHODS and r["fixed"] == "1"}
    check(len(fixed) == 429 and len(val) == 52)
    used = {}

    def add(a, reason):
        if a is not None:
            check(a in output and a[1] in INDEX)
            used.setdefault(a, reason)

    add(primary, "primary")
    for t in RULES:
        add((OLD, t), "previous")
    add((BASE, primary[1]), "matched")
    for i in range(8):
        add((BASE, f"fixed{i}"), "teacher")
    for k in METHODS:
        v = [(k, t) for t in settings[k]]
        check(len(v) == 4 and v[0] in fixed)
        add(v[0], "validation_fixed")
        add(min(v[1:], key=lambda a: rank(val[a])), "validation_adaptive")
    for tag in ("endpoint", "trajectory", "released"):
        a = tuple(winners[tag])
        check(a in used)
        add(mate(a), "counterpart")
    add(mate(primary), "counterpart")

    def selection(a):
        score = int(output[a]["hits"])
        n = INDEX[a[1]].minimum
        return (0, n) if score >= 2682 else (1, -score, n)

    for k in METHODS:
        add(min((a for a in fixed if a[0] == k), key=selection), "test_fixed")
    check(len(used) <= 60)

    def fill(a):
        score = int(output[a]["hits"])
        return (
            score < 2650,
            forecast[a[0]] * int(output[a]["tokens"]),
            -score,
            METHODS.index(a[0]),
            INDEX[a[1]].minimum,
        )

    for a in sorted(fixed, key=fill):
        if len(used) == 60:
            break
        if INDEX[a[1]].minimum:
            add(a, "time_control")
    check(len(used) == 60 and len(set(used)) == 60)
    rows = []
    for a, reason in used.items():
        v = output[a]
        price = forecast[BASE if a[0] == OLD else a[0]]
        rows.append(
            dict(
                service=key(a),
                mode=a[0],
                method=a[1],
                reason=reason,
                fixed=int(v["fixed"]),
                primary=int(a == primary),
                tokens=int(v["tokens"]),
                hits=int(v["hits"]),
                macs=int(v["macs"]),
                projected=price * int(v["tokens"]),
            )
        )
    return rows


def board():
    check_seals("BIRCH-BOARD", "BIRCH-BOARD-CODE")
    rows = records(TITLE)
    check(rows == [{k: str(v) for k, v in r.items()} for r in assemble()])
    return {r["service"]: (r["mode"], INDEX[r["method"]]) for r in rows}


def main(verify):
    if not verify:
        check(not (RESULTS / (TITLE + ".csv")).exists())
        rows = assemble()
        write(TITLE, rows)
    else:
        print("verified", len(board()))
    print("first", records(TITLE)[0])


if __name__ == "__main__":
    check(sys.argv[1:] in (["select"], ["verify"]))
    main(sys.argv[1] == "verify")
