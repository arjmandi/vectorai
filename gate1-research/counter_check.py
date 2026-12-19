"""Audit an entire receipt, including selection, packet geometry and paired question identities."""

from collections import Counter

import numpy as np
from angular_wire import BATCHES, SCHEDULE, inspect
from counter_reader import DIRECT, METHODS, flat
from counter_write import ARMS, MENU
from qa_direct import HEADER
from relation_static import MAGIC, STATIC
from turn_planes import LEVELS
from turn_trial import bytecheck

from common import verify


def require(ok, why):
    if not ok:
        raise ValueError(why)


def scores(row, ref, n, count, edited):
    require(row["tokens"] == n and len(row["trace"]) == row["nq"] == count, "Wrong denominator")
    require(len(row["edits"]) == edited and set(row["edits"]) <= {0, 1}, "Edited sites missing")
    require(0 <= row["top1"] <= n and sum(row["edits"]) <= row["top1"], "Lexical counts")
    require(n - row["top1"] >= edited - sum(row["edits"]), "Too few piece errors")
    tally = Counter()
    for q, r in zip(row["trace"], ref["trace"], strict=True):
        require(q["qid"] == r["qid"], "Question changed")
        a, b = q["range"]
        require(0 <= a < b <= n and b - a <= 32, "Span length")
        require(
            q["verified"] == q["exact"] * q["correct_surface"] * q["located"], "Wrong verification"
        )
        a, b, c = q["levels"]
        require(1 >= q["verified"] >= a >= b >= c >= 0, "Non-nested views")
        tally.update(
            verified=q["verified"],
            exact=q["exact"],
            located=q["located"],
            raw_48=a,
            raw_112=b,
            raw_224=c,
            preserved=q["verified"] * r["verified"],
            gained=q["verified"] * (1 - r["verified"]),
            lost=(1 - q["verified"]) * r["verified"],
        )
    for k in ("verified", "exact", "located", "raw_48", "raw_112", "raw_224"):
        require(row[k] == tally[k], "Count disagreement")
    if row is not ref:
        for k in ("preserved", "gained", "lost"):
            require(row[k] == tally[k], "Teacher cross-count disagreement")


def selected(mode, c, n, den):
    choices = c["choices"]
    require(len(choices) == 2 * len(MENU), "Number of alternatives")
    for j, item in enumerate(choices):
        require(
            MENU[j // 2] == (item["profile"], item["shift"]) and item["soft"] == bool(j % 2),
            "Wrong selection menu",
        )
        loss = item["sse"] / max(den, 1e-10) + item["mismatch"] / n
        require(np.isfinite(loss) and item["loss"] == loss, "Objective changed")
    j = min(range(len(choices)), key=lambda i: choices[i]["loss"])
    require(c["index"] == j and all(c[k] == v for k, v in choices[j].items()), "Selection changed")
    require(
        c["calls"]
        == {
            "row": 0,
            "once": 0,
            "fast": 6,
            "direct": 12,
            "damped": 24,
            "exact": 24,
            "position": 1,
            "prior": 0,
            "nominal": 0,
            "single": 1,
            "frozen": 1,
            "stack": 4,
            "deep": 8,
            "tied": 16,
            "field": 16,
        }[mode],
        "Map count",
    )


def packet(w, mode, c, n, cap):
    r = c["rate"]
    require(len(w) == cap and not any(w[cap - r["padding"] :]), "Budget or padding mismatch")
    if mode in METHODS:
        k, base = flat(w)
        f, _ = inspect(base)
        batch, option = divmod(f[8], len(SCHEDULE))
        require(k == mode and f[5] == n and f[11] == int(c["soft"]), "Reader identifier")
        require(LEVELS[f[3]] == 1 and BATCHES[batch] == 128, "Acquisition rule")
        require(SCHEDULE[option] == (12, 24.0, c["profile"], c["shift"]), "Header options")
        require((f[9], f[10]) == (r["regions"], r["signs"]), "Observation size")
    else:
        f = HEADER.unpack_from(w)
        require(
            f[0] == MAGIC
            and f[2] == STATIC.index(mode)
            and (f[5], f[6], f[7]) == (n, cap, r["body"]),
            "Wrong static header",
        )


def validate(row, source, scope, i, cap, pin, folder):
    n, q = source["n"], source["queries"]
    require(
        (row["scope"], row["i"], row["group"], row["lock"], row["n"], row["cap"], row["questions"])
        == (scope, i, source["group"], pin, n, cap, q),
        "Metadata or protocol mismatch",
    )
    for k in ("positions", "targets"):
        require(row[k] == source[k], "Edit set changed")
    require(set(row["sides"]) == {"before", "after"}, "Missing version")
    qids = None
    for side, uid in (("before", source["uid"]), ("after", source["alternate"])):
        s = row["sides"][side]
        require(s["uid"] == uid and s["source_bytes"] == source["size"], "Source mismatch")
        require(0 < s["center"] <= s["energy"], "State denominator")
        ref = s["teacher"]
        scores(ref, ref, n, q, len(source["positions"]))
        trace = [a["qid"] for a in ref["trace"]]
        if qids is not None:
            require(trace == qids, "Pair alignment")
        qids = trace
        arms = s["outcomes"]
        require(set(arms) == set(ARMS), "Arm set changed")
        require(
            s["selected"] == min(DIRECT, key=lambda k: arms[k]["write"]["loss"]),
            "Selector disagreement",
        )
        for mode, item in arms.items():
            c = item["write"]
            bytecheck(c, cap)
            require(
                np.isclose(item["sse"], c["sse"], rtol=1e-6, atol=1e-7),
                "Restored state differs from fit",
            )
            if mode in METHODS:
                selected(mode, c, n, s["center"])
                require(
                    item["calls"] == c["calls"]
                    and len(item["first_edits"]) == len(source["positions"]),
                    "Method mismatch",
                )
            else:
                r = c["rate"]
                require(
                    item["calls"] == 0 and r["quantized_bits"] + r["fill_bits"] == 8 * r["body"],
                    "Static bit count",
                )
            if folder is not None:
                w = verify(folder / side / mode, item["sha256"]).read_bytes()
                packet(w, mode, c, n, cap)
            scores(item, ref, n, q, len(source["positions"]))
