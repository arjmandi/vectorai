"""Assess the change in loss at a fixed additional training budget."""

import sys

from src.aspen import SAMPLES
from src.laurel import FULL, MENU, READERS, TRAIN
from src.pine_data import receipt
from src.rowan import check
from src.velocity_store import check_seals

from .poplar_grade import compare, load, publish, screen, summarize


def charges():
    for stage in ("pilot", "fit"):
        a, b = [receipt("laurel_" + name + "_" + stage)[0] for name in TRAIN]
        for k in (
            "pairs",
            "positives",
            "marked",
            "steps",
            "params",
            "seed",
            "step",
            "base_before",
            "joint_before",
            "mac",
            "padded_mac",
            "extra",
            "order",
        ):
            check(a[k] == b[k])
        check(
            int(b["steps"]) == (9 if stage == "pilot" else 2332)
            and int(b["pairs"]) == (288 if stage == "pilot" else 74546)
        )
        check(a["sha256"] != b["sha256"])


def pairs(logs):
    full = ("original", *FULL)
    for k in logs:
        name, method, f, mode = k
        choices = [full]
        if name in TRAIN:
            choices.append(("adapted", method, f, mode))
            if name == "legal":
                choices.append(("further", method, f, mode))
        if mode == "both" and f == 0.25:
            choices.append((name, method, f, "omit"))
        for t in dict.fromkeys(choices):
            if k != t:
                yield k, t


def grade(stage):
    book, z = load(stage, "laurel", READERS, MENU)
    logs, info, groups, sizes = summarize(stage, book, z, READERS, MENU, z["answer"][0])
    full = ("original", *FULL)
    table = []
    if stage != "pilot":
        seed = 172711 + int(stage == "check")
        table = list(compare(stage, seed, logs, info, sizes, pairs(logs), None))
        for r in table:
            main = (
                stage == "check"
                and r["reader"] == "legal"
                and r["other"] in ("further", "adapted")
                and r["rate"] == 0.25
                and r["level"] == 0.25
                and r["mode"] == r["against"] == "both"
            )
            r["primary"] = int(main)
            if main:
                print("main", r["other"], r["f1"], r["lo_f1"], r["hi_f1"], flush=True)
        check(sum(r["primary"] for r in table) == (2 if stage == "check" else 0))
    return screen(logs, logs[full]), groups, table


def main(checking):
    check_seals(
        "LAUREL-PLAN",
        "LAUREL-CORE",
        "LAUREL-DEVICE",
        "LAUREL-FIT-CODE",
        "LAUREL-GRADE-CODE",
        "LAUREL-READ-CODE",
        "POPLAR-GRADE-CODE",
        *["LAUREL-" + s.upper() for s in SAMPLES],
        *["LAUREL-" + t.upper() + "-" + m for t in TRAIN for m in ("PILOT", "FIT")],
    )
    charges()
    publish("laurel", SAMPLES, grade, checking)


if __name__ == "__main__":
    main({"verify": True, "export": False}[sys.argv[1]])
