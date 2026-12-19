"""Add the free proposal, check costs and separate the change in quality into paired terms."""

import numpy as np

from .beacon import require
from .beacon_stats import interval, transforms
from .capacity_bench import ALL as EARLIER
from .capacity_bench import redrawn
from .conduit_grade import substitution
from .conduit_policy import FREE, JOINT, MAIN, OLD, PLANS, RANK, RETURN, TRIALS, charges
from .dividend_bench import column
from .menu_bound import Problem
from .verdict_policy import COLLECTIONS, PANELS

ALL = EARLIER + (FREE,)
PAIR = (OLD, RETURN, RANK, MAIN)


def extend(task, free, exact):
    (old,) = task.blocks
    require(
        len(old) == len(EARLIER) and len(ALL) == 6346 and all(t["method"] == FREE for t in free),
        "Missing competition",
    )
    return Problem([list(old) + [column(free, exact)]], task.budget)


def check_pair(rows, reference):
    labels = ("panel", "article", "n", "n_late", "n_hard")
    require(
        [[r[x] for x in labels] for r in rows] == [[r[x] for x in labels] for r in reference],
        "Different resampling unit",
    )


def improve(earlier, rows, reference):
    check_pair(rows, reference)
    w, names, former, _ = earlier
    scores = former.copy()
    labels = list(names)
    y = transforms(rows, w, ("f1",))["f1"]
    if y[0] > scores[0, 0]:
        labels[0] = FREE
    scores[:, 0] = np.maximum(scores[:, 0], y)
    require(
        (scores >= former).all() and np.array_equal(scores[:, 1:], former[:, 1:]),
        "Different fixed grades",
    )
    summary = dict(
        old=names[0],
        current=labels[0],
        before=former[0, 0],
        after=scores[0, 0],
        improved=int(np.count_nonzero(scores[1:, 0] > former[1:, 0] + 1e-12)),
        draws=len(w) - 1,
    )
    return (w, labels, scores, former), summary


def effects(section, local, adjustments, w):
    stats = {}
    for k in PAIR:
        pos = JOINT.index(k)
        stats[k] = redrawn(w, local[k], adjustments[pos], 16)[1]
    require(
        np.array_equal(stats[OLD]["source"], stats[RETURN]["source"])
        and np.array_equal(stats[MAIN]["source"], stats[RANK]["source"]),
        "Return-only changed the source",
    )
    for metric in ("f1", "late", "hard", "source"):
        values = substitution({k: stats[k][metric] for k in PAIR})
        for key, x in values.items():
            yield dict(panel=section, measure=metric, effect=key, **interval(x))


def prices(actions, summary):
    table = {(r["panel"], r["method"]): r for r in actions}
    for result in summary:
        name = result["method"]
        n = result["n"]
        parts = COLLECTIONS[result["panel"]]
        total = sum(int(table[p, name]["required"]) for p in parts)
        require(
            n == result["calls"] == result["extra"] and total == charges(name, n, result["buy0"]),
            "Wrong hybrid charge",
        )
        result["proposals"] = total
        result["proposal_rate"] = total / n
        result["issued_for_rank"] = n if name != FREE else 0
        result["issued_second"] = total - n
        result["eligible"] = int(name not in (RANK, RETURN))
        require(
            all(
                int(table[p, name]["reads"])
                == (PANELS[p] * PLANS[TRIALS[name][0]][1] // 16 if name != FREE else 0)
                for p in parts
            ),
            "Wrong number of calls",
        )


def combine(rows, tag, index):
    parts = COLLECTIONS[tag]
    keys = {"previous": OLD, "returned": RETURN, "ranked": RANK, "current": MAIN}
    totals = {}
    for group in ("stop_both", "new_read", "new_stop", "read_both"):
        local = [r for r in rows if r["panel"] in parts and r["group"] == group]
        require(tuple(r["panel"] for r in local) == parts, "Unmatched transitions")
        ivals = {
            k: sum(int(r[k]) for r in local)
            for k in ("n", "different", "changed_code", "gains", "losses")
        }
        values = {k: sum(float(r[k]) for r in local) for k in keys}
        require(ivals["gains"] + ivals["losses"] <= ivals["n"], "Spurious transition")
        totals[group] = dict(panel=tag, group=group, **ivals, **values)
    for k, method in keys.items():
        row = index[tag, method]
        require(
            sum(v["n"] for v in totals.values()) == row["n"]
            and abs(sum(v[k] for v in totals.values()) - row["n"] * float(row["f1"])) < 1e-8,
            "Unbalanced transitions",
        )
    for method, group in ((OLD, "new_read"), (MAIN, "new_stop")):
        require(
            totals["stop_both"]["n"] + totals[group]["n"] == index[tag, method]["buy0"],
            "Changed number of zero decisions",
        )
    return list(totals.values())
