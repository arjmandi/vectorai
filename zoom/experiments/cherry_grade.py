"""Verify the unpaid answer and every terminal omission before grading."""

import sys

import numpy as np

from src import mango, mint, papaya_order, quince
from src.cherry_grade import Study, Work, lengths, results, verify_return
from src.data import RESULTS, squad
from src.guten import check
from src.mango_replay import offers, paid
from src.nectarine import routes
from src.pansy import PRODUCT, STAGES
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .cherry_fit import reopen
from .common import write
from .guava import prior
from .mint_grade import fixed_panel, prepare
from .pansy_grade import reopen as previous
from .sundew_price import reopen as cost


def build(stage, before, fit):
    d = mango.reopen(stage)
    q = quince.reopen(stage)
    path = papaya_order.reopen(stage)
    inp = mint.reopen(stage)
    actions, control = verify_return(before, q, path, inp)
    leader = inp["leader"].astype(int)
    i = np.arange(len(leader))
    m, _, h, _, _ = routes()[3]
    check(h == m == 0)
    width, one = lengths(d, leader)
    check(
        np.array_equal(fit["available"], d["lengths"].sum(1))
        and np.array_equal(fit["selected"], d["lengths"][i, leader])
    )
    check(int(width.sum()) == int(table("mango_" + stage + "_forecasts")[0]["pieces"]))
    check((d["choices"][0, i, leader, PRODUCT, 1] <= one).all())
    old = paid(stage, d)[0][0, :, :, :2]
    docs = squad(stage).docs
    fresh = offers(d, docs)[0, i, leader, PRODUCT]
    address = np.concatenate([old, fresh[:, None]], axis=1).astype(int)
    j = np.column_stack([d["ids"], d["ids"][i, leader]])
    check((address[:, :, 0] >= 0).all() and (address[:, :, 1] > address[:, :, 0]).all())
    check((address[:, :, 1] <= np.array([len(t) for t in docs])[j]).all())
    work = Work(path["order"][h], leader, actions, width, d["question"], address)
    for k in range(9):
        work.trace(np.full(len(i), k))
    return work, [dict(stage=stage, **t) for t in control]


def run(stage, action):
    check(stage in STAGES and action in ("export", "verify"))
    uid = stage.upper()
    check_seals(
        "CHERRY-PLAN",
        "CHERRY-CHECK-PLAN",
        "CHERRY-CORE",
        "CHERRY-FIT-CODE",
        "CHERRY-GRADE-CORE",
        "CHERRY-GRADE-CODE",
        "CHERRY-TUNE-PREDICTED",
        "CHERRY-CHECK-PREDICTED",
        "MINT-" + uid + "-GRADED",
        "MINT-RULES-CORE",
        "PANSY-" + uid + "-GRADED",
        "SUNDEW-JOINT",
        "SUNDEW-" + uid + "-GRADED",
        "NECTARINE-GRADE-CORE",
        "MINT-GRADE-CODE",
    )
    if action == "verify":
        check_seals("CHERRY-" + uid + "-GRADED")
    fit = reopen(stage)
    earlier = prior(stage)
    before = prepare(stage, earlier["limit"])
    study = Study.make(before, fit)
    work, control = build(stage, before, fit)
    print(
        "verified returns",
        stage,
        sum(z["n"] for z in control),
        sum(z["omitted"] for z in control),
        flush=True,
    )
    w, counts, panel, anchor, prices = fixed_panel(stage, before, earlier["fixed"])
    check(
        table("mint_" + stage + "_costs") == [{k: str(v) for k, v in row.items()} for row in prices]
    )
    print("verified prices", stage, flush=True)
    data, scores, pairs, events = results(
        stage, study, work, w, counts, panel, anchor, previous(stage), cost(stage)
    )
    name = "cherry_" + stage + "_"
    path = RESULTS / (name + "articles.npz")
    check(action == "export" or path.exists())
    save(path, data)
    for suffix, rows in (
        ("omissions", control),
        ("scores", scores),
        ("paired", pairs),
        ("joint", events),
    ):
        tag = name + suffix
        if action == "export":
            write(tag, rows)
        check(table(tag) == [{k: str(v) for k, v in r.items()} for r in rows])
        print("verified", stage, action, suffix, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
