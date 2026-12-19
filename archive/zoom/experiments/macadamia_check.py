"""Identify the binding competitors and verify the small direct programs before service."""

import sys

import numpy as np

from src import macadamia as m
from src import mango, mint, mint_rules, papaya_order, quince
from src.cashew_grade import value, words
from src.guten import check
from src.mango_replay import REFERENCE, offers, paid
from src.mint_grade import ORIGINAL, SIZE, fixed_index
from src.mint_stats import describe
from src.pansy import PRODUCT
from src.quince import PROFILES, closing, winners
from src.sumac_data import table
from src.velocity_store import check_seals

from .ash_grade import sets
from .ash_read import population
from .common import score, tokens, write
from .guava import prior
from .mint_grade import prepare
from .papaya_path import system
from .quince_fixed import load


def all_controls(stage):
    d = prior(stage)
    before = prepare(stage, d["limit"])
    fixed, limit = load(stage)
    check(np.array_equal(before.book.limit, limit))
    board, counts = before.fixed(np.concatenate([fixed, d["fixed"]]))
    check(
        len(board) == SIZE
        and np.array_equal(
            counts.ravel(), [int(x["unique"]) for x in table("mint_" + stage + "_rules")]
        )
    )
    price = board[:, 0, 6] / limit[0, 0]
    check(np.array_equal(board[:, :, 6], price[:, None] * limit[:, 0]))
    y = board[:, :, :4].sum(1) / limit.sum(0)[[0, 0, 1, 2]]
    loss = (y[REFERENCE] - y).max(1)
    summary = []
    for depth in range(9):
        pool = np.flatnonzero(price == depth)
        j = pool[y[pool, 0].argmax()]
        i = pool[loss[pool].argmin()]
        summary.append(
            dict(
                stage=stage,
                depth=depth,
                n=len(pool),
                best=int(j),
                f1=y[j, 0],
                closest=int(i),
                deficit=loss[i],
                strict=int((loss[pool] <= 1.0e-12).sum()),
                tolerant=int((loss[pool] <= 0.01 + 1.0e-12).sum()),
            )
        )
    if stage == "check":
        for key in (m.PRODUCT, m.ONE, m.SAFE, m.SECOND):
            row = summary[m.Spec.of(key).calls]
            check(
                abs(loss[key] - row["deficit"]) < 1.0e-12
                if key == m.SAFE
                else abs(y[key, 0] - row["f1"]) < 1.0e-12
            )
        check(
            {int(r["index"]) for r in table("mint_check_costs")}
            == {m.BOX, m.HALF, m.SECOND, m.PEAK, m.SPLIT}
        )
    return board[list(m.FIXED), :, :6].copy(), summary


def inspect(stage):
    archive, summary = all_controls(stage)
    d = mango.reopen(stage)
    q = quince.reopen(stage)
    paths = papaya_order.reopen(stage)
    raw = paid(stage, d)[0]
    reader, _ = system(stage, q)
    observations = mint.reopen(stage)
    action = mint_rules.reopen(stage)
    data, query = population(stage)
    group = sets(d["ids"] == data.labels[query, None], q["opening"])
    _, cluster = np.unique(data.cluster[query], return_inverse=True)
    loc = offers(d, data.docs)[0, :, :, PRODUCT]
    n = len(query)
    i = np.arange(n)

    def sources(name):
        return q["source"][quince.NAMES.index(name)]

    results = []
    for h, k in enumerate(m.FIXED):
        spec = m.Spec.of(k)
        label = describe(k)
        check(
            (spec.source, spec.network, spec.calls)
            == (label["ordering"], label["reader"], label["depth"])
        )
        p = m.magnitude(
            spec, sources("gather_box"), sources("gather_field"), sources("rescue_field")
        )
        leader = p.argmax(1)
        order = m.address(spec, p, q["opening"])
        j = order[:, 0]
        if k not in m.CONDITIONAL:
            check(k < ORIGINAL)
            a = PROFILES.index((spec.source, spec.u, spec.v))
            check(np.array_equal(q["order"][a], order))
        else:
            check(np.array_equal(p, reader.p) and np.array_equal(leader, observations["leader"]))
        compact = omitted = 0
        take = np.ones(n, bool)
        if k == m.PRODUCT:
            take[:] = False
            compact = n
            chosen = leader
            pos = loc[i, leader]
        else:
            obs = raw[spec.network]
            selected = obs[i, j]
            chosen = j
            if spec.calls == 2:
                if k == m.SECOND:
                    a = 9
                    next_id = m.second(reader, i, j, selected)
                    check(np.array_equal(paths["order"][a, :, :2], np.column_stack([j, next_id])))
                    expect = paths["win"][a, :, 1]
                else:
                    next_id = order[:, 1]
                    w = q["premium"][quince.PREMIUMS.index((2, 8))]
                    expect = winners(order, closing(d["prior"], obs, w))[0, :, 1]
                left = m.best(reader.prior, i, j, next_id, selected, obs[i, next_id])
                chosen = np.where(left, j, next_id)
                check(np.array_equal(chosen, expect))
            if k in (m.PEAK, m.SPLIT):
                a, level, t = fixed_index(k)
                check(level == 1)
                r = spec.network
                left = obs[i, j, :2].astype(int)
                right = loc[i, leader].astype(int)

                def literal(site, ab):
                    return [
                        data.docs[d["ids"][row, col]][x:y]
                        for row, (col, (x, y)) in enumerate(zip(site, ab, strict=True))
                    ]

                same = m.shared(literal(j, left), literal(leader, right), tokens)
                rich = reader.x.rich.after(i, j, selected)
                weak = reader.x.weak.after(i, j, selected)
                reliability = observations["reliability"][r, i, j, 1 if k == m.PEAK else 4]
                cheap = d["choices"][0, i, leader, PRODUCT, 5:7].min(1)
                take = m.return_rule(k, p, reader.locator, j, rich, weak, reliability, cheap, same)
                check(np.array_equal(np.where(take, j, 8), action[a, 0, t]))
                needed = m.compact_needed(k, leader, j)
                omitted = int((~needed).sum())
                compact = n - omitted
                same[~needed, 1:] = 0.0
                cheap[~needed] = 0.0
                check(
                    np.array_equal(
                        take,
                        m.return_rule(
                            k, p, reader.locator, j, rich, weak, reliability, cheap, same
                        ),
                    )
                )
            pos = np.where(take[:, None], obs[i, chosen, :2], loc[i, leader])
            chosen = np.where(take, chosen, leader)
        txt = words(np.column_stack([d["ids"][i, chosen], pos]).astype(int), data.docs)
        y = value(txt, data, query, group, score)
        by_group = np.zeros_like(archive[h])
        np.add.at(by_group, cluster, y)
        err = float(np.abs(by_group - archive[h]).max())
        check(err < 1.0e-9)
        results.append(
            dict(
                stage=stage,
                **label,
                n=n,
                compact=compact,
                omitted=omitted,
                returned=int((~take).sum()),
                f1=y[:, 0].mean(),
                source=y[:, 1].mean(),
                late=y[:, 2].sum() / group["late"].sum(),
                hard=y[:, 3].sum() / group["hard"].sum(),
                max_error=err,
            )
        )
    return summary, results


def run(stage, action):
    check(stage in ("tune", "check") and action in ("export", "verify"))
    check_seals(
        "MACADAMIA-PLAN",
        "MACADAMIA-CORE",
        "MACADAMIA-CHECK-CODE",
        "CASHEW-GRADE-CORE",
        "MINT-" + stage.upper() + "-GRADED",
        "MINT-GRADE-CODE",
        "MINT-RULES-CORE",
        "PAPAYA-ORDER-CODE",
    )
    for tag, rows in zip(("front", "fixed"), inspect(stage), strict=True):
        name = "macadamia_" + stage + "_" + tag
        if action == "export":
            write(name, rows)
        check(table(name) == [{k: str(v) for k, v in x.items()} for x in rows])
        print(stage, tag, action, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
