"""Grade the full fixed catalogue before designing any new adaptive policy."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.mango import reopen
from src.mango_grade import score_rows
from src.mango_replay import N_FIXED, Tape, offers, paid
from src.quince import reopen as schedules
from src.quince_fixed import FREE, checks, frontier, pack, payments, summary, unpack
from src.quince_stats import earlier
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import score, write


def prior(stage):
    check_seals("MANGO-" + stage.upper() + "-GRADED")
    with np.load(RESULTS / f"mango_{stage}_articles.npz") as f:
        return dict(f)


def outcomes(stage, d, a, raw):
    from .ash_grade import sets
    from .ash_read import population

    data, q = population(stage)
    check(np.array_equal(q, d["item"]))
    gold = d["ids"] == data.labels[q, None]
    group = sets(gold, a["opening"])
    _, cluster = np.unique(data.cluster[q], return_inverse=True)
    n = len(q)
    cheap = offers(d, data.docs).transpose(0, 3, 1, 2, 4).reshape(FREE, n, 8, 2)
    positions = np.concatenate([cheap, raw[..., :2].astype("i")])
    ranks = np.tile(np.arange(8, dtype="u1"), len(positions))
    tape = Tape(
        np.broadcast_to(ranks[:, None], (len(ranks), n)),
        positions.transpose(0, 2, 1, 3).reshape(-1, n, 2),
        None,
    )
    scores = [
        x.reshape(len(positions), 8, n).transpose(0, 2, 1)
        for x in score_rows(tape, d, data, q, score)
    ]
    check(np.all(scores[1] == gold))
    return scores, group, cluster


def name(stage):
    return "quince_" + stage + "_"


def load(stage):
    path = RESULTS / (name(stage) + "fixed.npz")
    with np.load(path) as f:
        d = dict(f)
    x = unpack(d)
    checks(x, d["limit"])
    return x, d["limit"]


def run(stage, action):
    check(stage in ("tune", "check") and action in ("export", "replay", "verify"))
    check_seals(
        "QUINCE-PLAN",
        "QUINCE-CORE",
        "QUINCE-CAPTURE-CODE",
        "QUINCE-" + stage.upper() + "-ORDERS",
        "MANGO-GRADE-CODE",
        "QUINCE-FIXED-CODE",
    )
    if action != "export":
        check_seals("QUINCE-" + stage.upper() + "-FIXED")
    previous = prior(stage)
    if action != "replay":
        d = reopen(stage)
        a = schedules(stage)
        raw, cost = paid(stage, d)
        scores, group, cluster = outcomes(stage, d, a, raw)
        print("observed", stage, len(cluster), flush=True)
        values = payments(d, a, raw, cost, scores, group, cluster, previous)
        print("counted", values.shape, flush=True)
        data = pack(values, previous["limit"])
        save(RESULTS / (name(stage) + "fixed.npz"), data)
        del data
    x, limit = load(stage)
    if action != "replay":
        check(np.array_equal(values, x))
        del values
    check(
        np.array_equal(previous["limit"], limit)
        and np.array_equal(previous["values"][:N_FIXED], x[:N_FIXED])
    )
    for k, rows in (
        ("depths", summary(stage, limit, x)),
        ("frontier", frontier(stage, limit, x)),
        ("paired", earlier(stage, previous, x)),
    ):
        target = name(stage) + k
        if action == "export":
            write(target, rows)
        check(table(target) == [{k: str(v) for k, v in row.items()} for row in rows])
        print("verified", stage, action, k, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
