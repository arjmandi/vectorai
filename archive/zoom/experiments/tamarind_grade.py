"""Use independently reproduced rankings and freeze tune choices before the second block."""

import sys

import numpy as np

from src.data import RESULTS, squad
from src.guten import check
from src.sumac_data import table
from src.tamarind import read_strings
from src.tamarind_grade import SLACK, STRICT, archive, contrasts, ranks, scoreboard, select
from src.tamarind_rank import recorded
from src.velocity_store import check_seals

from .tamarind_rank import seals
from .tamarind_read import confirm


def queue(p):
    from src.cashew import load
    from src.yew import ordered

    check_seals("CASHEW-GRADED")
    i = ordered("check", p.ids, p.queries)
    docs, asks = load("check")
    check(docs == p.docs and asks == [p.queries[j] for j in i])
    (r,) = [
        r
        for r in table("cashew_paired")
        if (r["allowance"], r["against"], r["metric"]) == ("1535", "eight", "source")
    ]
    target = len(i) * float(r["rival"]) / 100
    check(target == STRICT and int(np.ceil(target - 0.01 * len(i))) == SLACK)
    return i


def run(part, act):
    seals(part)
    check(act in ("export", "verify"))
    save = act == "export"
    check_seals("TAMARIND-GRADE-CORE", "TAMARIND-GRADE-CODE", f"TAMARIND-{part.upper()}-RANK")
    if not save:
        check_seals(f"TAMARIND-{part.upper()}-GRADE")
    y = recorded(part)
    p = squad(part)
    check(read_strings(part) == dict(query=p.queries, doc=p.docs))
    labels = p.labels
    x = ranks(y, labels)
    name = f"tamarind_{part}"
    rows = scoreboard(x, "full")
    arrays = archive(x, p.cluster)
    if part == "tune":
        confirm("tamarind_choice", select(x), save)
    else:
        picks = table("tamarind_choice")
        paired = contrasts(x, p.cluster, "full", picks)
        ix = queue(p)
        rows += scoreboard(x[:, ix], "queue")
        arrays.update({"queue_" + k: v for k, v in archive(x[:, ix], p.cluster[ix]).items()})
        paired += contrasts(x[:, ix], p.cluster[ix], "queue", picks)
        confirm("tamarind_paired", paired, save)
    confirm(name + "_summary", rows, save)
    path = RESULTS / f"{name}_articles.npz"
    if save:
        with path.open("xb") as f:
            np.savez_compressed(f, **arrays)
    with np.load(path) as a:
        check(set(a) == set(arrays) and all(np.array_equal(a[k], v) for k, v in arrays.items()))
    print("verified", part, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
