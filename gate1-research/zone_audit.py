"""Validate all application choices, prices, identities and packet hashes."""

import numpy as np
from counter_check import packet, require
from counter_reader import DIRECT, METHODS
from counter_write import ARMS
from number_fit import AIMS, key, select
from turn_trial import bytecheck
from zone_fit import digest
from zone_planes import PLANS
from zone_wire import inspect, tag

from common import verify


def candidate_audit(seq, n, energy):
    require(len(seq) == 2 * len(PLANS), "Incomplete measurements")
    for j, item in enumerate(seq):
        require(item["plan"] == j // 2 and item["soft"] == bool(j % 2), "Wrong plan or lift")
        require(0 <= item["digit_mismatch"] <= item["mismatch"] <= n, "Invalid direction counts")
        require(item["sse"] >= 0 and np.isfinite(item["sse"]), "Bad state cost")
        require(item["loss"] == item["sse"] / energy + item["mismatch"] / n, "Wrong objective")
        if j % 2:
            for k in ("mismatch", "digit_mismatch", "calls"):
                require(seq[j - 1][k] == item[k], "Lift changed the first choice")


def audit(row, meta, i, cap, side, folder, screen):
    uid = meta["uid" if side == "before" else "alternate"]
    n = meta["n"]
    require(
        (row["i"], row["uid"], row["cap"], row["n"], row["side"], row["source_bytes"])
        == (i, uid, cap, n, side, meta["size"]),
        "Wrong version or rate",
    )
    require(
        (screen["i"], screen["cap"], screen["uid"], screen["side"], screen["n"], screen["input"])
        == (i, cap, uid, side, n, row["target"]),
        "Wrong measurement grid",
    )
    require(0 < row["center"] <= row["energy"] and 0 <= row["digits"] <= n, "Invalid input")
    require(
        set(row["choices"]) == set(METHODS) and set(row["modes"]) == set(AIMS), "Incomplete study"
    )
    for seq in row["choices"].values():
        candidate_audit(seq, n, row["center"])
    for a, policy in row["modes"].items():
        items = policy["outcomes"]
        require(set(items) == set(ARMS), "Missing method")
        for name, trial in items.items():
            w = None if folder is None else verify(folder / a / name, trial["sha256"]).read_bytes()
            c = trial["write"]
            bytecheck(c, cap)
            if name in METHODS:
                seq = row["choices"][name]
                j = select(seq, a)
                require(
                    j == c["index"] and all(c[k] == v for k, v in seq[j].items()),
                    "Selection differs",
                )
                target = screen["plans"][j // 2]
                require(
                    target["j"] == c["plan"] and c["rate"] == target["rate"], "Plan audit changed"
                )
                if w is not None:
                    f, _ = inspect(w)
                    require(
                        (f[2], f[5], f[6], f[8], f[9], f[10], f[11])
                        == (
                            METHODS.index(name),
                            n,
                            cap,
                            j // 2,
                            c["rate"]["regions"],
                            c["rate"]["signs"],
                            int(c["soft"]),
                        ),
                        "Paid header mismatch",
                    )
                    require(
                        digest(tag(w, "field", False)) == target["sha256"],
                        "Selected different signs",
                    )
            else:
                require(trial == row["modes"]["base"]["outcomes"][name], "State control changed")
                if w is not None:
                    packet(w, name, c, n, cap)
        winner = min(DIRECT, key=lambda k: key(items[k]["write"], a))
        require(policy["selected"] == winner, "Selection among direct readers changed")


def agreement(read, source, screen):
    for a, policy in read["modes"].items():
        for name, rec in policy["outcomes"].items():
            if name not in METHODS:
                continue
            plan = source["modes"][a]["outcomes"][name]["write"]["plan"]
            s = screen["plans"][plan]
            flags = [int(name in x["hits"]) for x in s["sites"]]
            require(
                rec["first_edits"] == flags and rec["initial_correct"] == s["all_correct"][name],
                "Independent replay changed the first decision",
            )
