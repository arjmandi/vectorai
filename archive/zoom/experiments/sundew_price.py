"""Compute and cross-check 50,005 mixture programs for each observed queue."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.mango_replay import REFERENCE
from src.mango_stats import DRAWS, SEED
from src.mint_grade import SIZE
from src.sumac_data import table
from src.sundew import BILLS, EPS, GAP, VERIFY, Panel
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .guava import prior
from .mint_grade import prepare
from .quince_fixed import load


def path(stage):
    check(stage in ("tune", "check"))
    return RESULTS / ("sundew_" + stage + "_certificate.npz")


def reopen(stage):
    check_seals("SUNDEW-" + stage.upper() + "-PRICES")
    with np.load(path(stage)) as z:
        return dict(z)


def rebuild(stage):
    d = prior(stage)
    before = prepare(stage, d["limit"])
    fixed, limit = load(stage)
    check(np.array_equal(before.book.limit, limit))
    board, num = before.fixed(np.concatenate([fixed, d["fixed"]]))
    check(
        np.array_equal(num.ravel(), [int(x["unique"]) for x in table("mint_" + stage + "_rules")])
    )
    check(len(board) == SIZE and len(limit) == 48)
    return Panel.from_all(board, limit, REFERENCE), limit


def draws(limit):
    n = len(limit)
    w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), DRAWS + 1).astype(float)
    w[0] = 1
    counts = (w @ limit)[:, [0, 0, 1, 2]]
    return w, counts


def describe(stage, record):
    p = record["programs"]
    v = record["valid"]
    ids = record["check"]
    check(p.shape == (DRAWS + 1, len(EPS) + len(BILLS), 24) and v[0])
    check(np.array_equal(v, np.all(record["counts"] > 0, axis=1)))
    check(
        set(ids[:, 0]) == {i for i in VERIFY if v[i]}
        and len(ids) == len(set(ids[:, 0])) * p.shape[1]
    )
    check(np.all(np.diff(p[v, : len(EPS), 19], axis=1) <= GAP))
    check(np.all(np.diff(p[v, len(EPS) :, 19], axis=1) <= GAP))
    expected = {float(r["tolerance"]): float(r["upper"]) for r in table("mint_" + stage + "_costs")}
    rows = []
    for j in range(p.shape[1]):
        t = p[v, j]
        typical = t[1:, 19]
        lo, median, hi = np.quantile(typical, [0.025, 0.5, 0.975])
        forward = j < len(EPS)
        if forward:
            check(abs(t[0, 19] - expected[EPS[j]]) < GAP)
        rows.append(
            dict(
                stage=stage,
                kind="price" if forward else "tolerance",
                index=j,
                tolerance=EPS[j] if forward else -1,
                allowance=0 if forward else BILLS[j - len(EPS)],
                alternatives=SIZE,
                unique=len(record["keep"]),
                draws=DRAWS,
                valid=int(v.sum() - 1),
                seed=SEED,
                observed=t[0, 19],
                lo=lo,
                median=median,
                hi=hi,
                zero=int((typical <= 1e-10).sum()),
                max_gap=np.abs(t[:, 18] - t[:, 19]).max(),
                max_violation=t[:, 20].max(),
                max_dual_error=np.abs(record["residual"][v, j]).max(),
                fallback=int((t[:, 23] == 2).sum()),
                maximum_iterations=int(t[:, 21].max()),
                checked=int((ids[:, 1] == j).sum()),
                max_check_error=ids[ids[:, 1] == j, 3].max(),
            )
        )
    return rows


def run(stage, action):
    check(action in ("export", "verify", "replay"))
    uid = stage.upper()
    check_seals(
        "SUNDEW-PLAN",
        "SUNDEW-PRICING",
        "SUNDEW-PRICE-CODE",
        "PANSY-" + uid + "-GRADED",
        "MINT-" + uid + "-GRADED",
        "MINT-GRADE-CORE",
        "MINT-GRADE-CODE",
        "LYCHEE-GRADE-CODE",
        "QUINCE-FIXED-CODE",
        "GUAVA-CORE",
    )
    if action != "export":
        check_seals("SUNDEW-" + uid + "-PRICES")
    if action == "replay":
        data = reopen(stage)
    else:
        panel, limit = rebuild(stage)
        w, counts = draws(limit)
        print("controls", stage, len(panel.keep), flush=True)
        data = panel.run(w, counts)
        check(action == "export" or path(stage).exists())
        save(path(stage), data)
    rows = describe(stage, data)
    label = "sundew_" + stage + "_prices"
    if action == "export":
        write(label, rows)
    check(table(label) == [{k: str(v) for k, v in r.items()} for r in rows])
    print(
        stage,
        action,
        "verified",
        len(rows),
        sum(r["fallback"] for r in rows),
        max(r["max_gap"] for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
