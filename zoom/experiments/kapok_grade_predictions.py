"""Grade the fixed per-question output and verify the full historical comparison by title."""

import sys

import numpy as np

from src.caraway_stats import aggregate, group_ids, ordered
from src.chervil_labels import tags
from src.data import RESULTS
from src.guten import WIDTHS, check
from src.jute import Sweep
from src.jute_stats import CASES, LIMIT
from src.kapok import ARMS
from src.kapok_bank import stream as banks
from src.kapok_decisions import stream
from src.kapok_panel import ANS, POINTERS, pack, report, summary
from src.kapok_scoring import decision, emissions
from src.lupine_grade import fresh, grade, header
from src.lupine_stats import unpack
from src.oregano_stats import ADDED
from src.oregano_stats import ANS as PRIOR
from src.sumac_data import table
from src.tarragon_stats import PANELS
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .jute_collect import reopen
from .jute_grade import offsets
from .kapok_select import chosen
from .lupine_previous import read
from .oregano_decide import restore
from .oregano_grade import before, earlier, thresholds


def shifted(z):
    results = []
    for (arm, kind), shift in zip(CASES, offsets(), strict=True):
        j = ARMS.index(arm)
        sweep = Sweep.make(z["scores"][:, j], z["key"][:, j], kind)
        selected = sweep.choice(shift)
        check((selected >= 0).all())
        k = np.arange(len(selected))
        results.append((z["words"][k, j, selected], z["costs"][k, j, selected]))
    return np.stack([r[0] for r in results], axis=1), np.stack([r[1] for r in results], axis=1)


def counted(b, v, y, price, multi):
    # Locate all four shifted winners in the already verified physical bank.
    lookup = {r.tobytes(): i for i, r in enumerate(b.words)}
    ids = np.array([lookup[r.tobytes()] for r in v])
    check(np.array_equal(price, b.cost[ids]))
    good = y[ids]
    return np.column_stack(
        [good, good & multi, good[:, None] & (price[:, None] <= np.asarray(WIDTHS))]
    )


def historical(part, past, old, raw, more, jute):
    y = before(part, past, old, raw)
    head, pointers, answers = unpack(y)
    multi = head[:, 4].astype(bool)
    final = grade(restore(part), more, thresholds(), past["verdict"], multi)
    a = np.concatenate([pointers, more], axis=1)
    g = np.concatenate([answers, final], axis=1)
    v = np.concatenate([a, jute], axis=1)
    n = len(multi)
    c = np.column_stack([head, a.reshape(n, -1), g.reshape(n, -1)])
    k = np.column_stack([head, v.reshape(n, -1)])
    check(c.shape[1] == ADDED + 3 * len(PRIOR) and k.shape[1] == LIMIT)
    flags = past["flags"]
    with (
        np.load(RESULTS / f"jute_{part}_titles.npz") as f,
        np.load(RESULTS / f"oregano_{part}_titles.npz") as h,
    ):
        for key, j in zip(PANELS[part], (np.ones(n, bool), flags, ~flags), strict=False):
            groups = group_ids(past["groups"][j])
            check(
                np.array_equal(ordered(aggregate(groups, c[j])), ordered(h[key][:, : c.shape[1]]))
            )
            check(np.array_equal(ordered(aggregate(groups, k[j])), ordered(f[key][:, :LIMIT])))
    return v, g


def group(part):
    winners, cut = chosen()
    past = read(part)
    old = earlier(part, past)
    other = restore(part)
    z = reopen(part)
    check(
        table(f"kapok_{part}_decisions")[-1]["inputs"]
        == str(past["records"])
        == str(other["records"])
        == str(z["records"])
    )
    proposals, price = shifted(z)
    titles = []
    views = []
    controls = []
    outputs = []
    for i, (b, rec, (_, _, title, seen, t)) in enumerate(
        zip(banks(part), stream(part), tags(part), strict=True)
    ):
        check(np.array_equal(header(t), past["head"][i]) and seen == past["flags"][i])
        titles.append(title)
        raw, score, y = decision(b, t, rec)
        views.append([fresh(v, i, t) for v in [*old[:2], other]])
        controls.append(counted(b, proposals[i], y, price[i], header(t)[4]))
        outputs.append((raw, score))
        if (i + 1) % 1000 == 0:
            print("joined", part, i + 1, flush=True)
    check(np.array_equal(group_ids(titles), past["groups"]))
    h = [np.stack(rows) for rows in zip(*views, strict=True)]
    v, g = historical(part, past, old, h[:2], h[2], np.stack(controls))
    raw, score = (np.stack(v) for v in zip(*outputs, strict=True))
    issued = emissions(raw, score, cut, past["verdict"], past["head"][:, 4].astype(bool))
    return pack(part, past, v, g, raw, issued, winners)


def run(part, act):
    check(part in ("val", "eval") and act in ("export", "verify", "replay"))
    check_seals(
        "KAPOK-DECIDE-PLAN",
        "KAPOK-SELECT",
        "KAPOK-SELECT-CODE",
        "KAPOK-DECIDE",
        "KAPOK-PANEL",
        "KAPOK-PANEL-CODE",
        "KAPOK-SELECTED",
        "KAPOK-" + part.upper() + "-DECISIONS",
        "JUTE-" + part.upper() + "-GRADED",
        "OREGANO-" + part.upper() + "-GRADED",
    )
    if act != "export":
        check_seals("KAPOK-" + part.upper() + "-PANEL")
    name = f"kapok_{part}_"
    path = RESULTS / (name + "predictions.npz")
    if act != "replay":
        data = group(part)
        if act == "export":
            print(part, save(path, data), flush=True)
        else:
            with np.load(path) as f:
                check(set(f) == set(data) and all(np.array_equal(v, f[k]) for k, v in data.items()))
        del data
    tables = dict(pointers=[], answers=[], paired=[], widths=[])
    winners, _ = chosen()
    with np.load(path) as f:
        check(
            tuple(f["answers"]) == ANS
            and tuple(f["pointers"]) == POINTERS
            and np.array_equal(f["choices"], winners)
        )
        for key in PANELS[part]:
            d = f[key]
            for k, rows in zip(tables, (*summary(key, d), *report(key, d, winners)), strict=True):
                tables[k].extend(rows)
            print(part, act, key, len(d), flush=True)
    for k, data in tables.items():
        key = name + k
        if act == "export":
            write(key, data)
        check(table(key) == [{k: str(v) for k, v in row.items()} for row in data])
        print("verified", key, len(data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
