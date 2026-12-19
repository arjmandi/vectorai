"""After all address choices are stored, join the immutable response grades."""

import sys

import numpy as np

from src.cress_access import books
from src.cress_finish import BILL, menu
from src.cress_grade import GROUPS, OLD, choose, flags, load, path_for, selected, unpack
from src.cress_store import open_book, table
from src.guten import check
from src.poppy_evaluation import CHANGE, OUTPUT, evaluate, losses
from src.poppy_learn import target
from src.poppy_store import PER, graph, read
from src.tulip import ROOT, save
from src.velocity_store import check_seals
from src.verbena_cost import subset

from .common import write


def small(v):
    x = v.astype("u2")
    check(np.array_equal(v, x))
    return x


def inherited(q, record):
    # First occurrence of each physical input in each path. Within-request sharing only.
    groups = q.groups[q.starts + q.index]
    used = np.ones_like(groups, bool)
    used[:, 1] = groups[:, 0] != groups[:, 1]
    used[:, 2] = (groups[:, 2] != groups[:, 1]) & (groups[:, 2] != groups[:, 0])
    count = used.sum(1)
    inp = (q.inputs[groups] * used).sum(1)
    length = record.measurements[q.starts + q.index, 0]
    out = (length * used).sum(1)
    zero = np.zeros_like(count)
    data = np.column_stack([zero, count, zero, count, inp, out]).astype("i4")
    check((data[:, 1] <= 3).all() and (data[:, 3:] >= 1).all())
    return data


def aggregate(r, f, records, ref, info, orders, roster):
    from .poppy_targets import FIELDS

    key = r["book"]
    check(
        key == info["book"] == roster[0]["book"] == orders["book"]
        and orders["forecast"] == f["sha"]
    )
    check(orders["sha"] == info["orders"])
    m = menu()
    z = open_book(info, "finish")
    check(
        tuple(z["columns"]) == BILL
        and tuple(z["names"]) == m.names
        and np.array_equal(z["owner"], m.refs)
    )
    a, old, _, _ = graph(r, False)
    pick = np.concatenate((z["pick"], a.index), axis=1)
    check((pick >= 0).all() and (pick < a.sizes[:, None, :]).all())
    expense = np.stack([inherited(*v) for v in records])
    bill = np.concatenate([z["bill"], expense], axis=1)
    amount = np.array([len(q.inputs) for q, _ in records])
    groups = subset(a.index, amount)[:, [0, 1, 3]]
    check(np.array_equal(bill[:, np.flatnonzero(m.full)[0], 3], amount))
    check(np.array_equal(groups[:, 0], np.ones(PER, bool)))
    y = target(r, ref)
    index = pick + a.start[:, None, :]
    nested = np.r_[flags()["nested"], [not x.endswith("__independent") for x in old]]
    count = groups.sum(0)
    # Chunk address and movement checks to cap peak resident memory.
    changes = []
    extra = []
    parts = []
    cases = roster[2]
    missed = losses(cases, pick)
    for start in range(0, len(nested), 1024):
        sl = slice(start, start + 1024)
        grades = y[index[:, sl]]
        out, moves = evaluate(grades, FIELDS, missed[:, sl], nested[sl])
        changes.append(small(moves))
        extra.append(small(out[..., 2:]))
        totals = np.stack([grades[mask, ..., :2].sum(0) for mask in groups.T])
        check(np.allclose(out[..., :2], totals[0]))
        parts.append(totals)
    prices = np.stack([bill[mask].sum(0) for mask in groups.T]).astype("i4")
    return old, dict(
        count=small(count),
        scores=np.concatenate(parts, axis=1),
        prices=prices,
        extras=np.concatenate(extra),
        transitions=np.concatenate(changes),
    )


def old_check(g, split):
    with np.load(ROOT / "results" / ("poppy_" + split + "_books.npz")) as z:
        check(np.array_equal(z["books"], g.books) and tuple(z["policies"]) == g.old)
        y = z["values"][:, -OLD:]
        check(
            np.allclose(y[..., :2], g.scores[:, 0, -OLD:])
            and np.array_equal(y[..., 2:], g.extra[:, -OLD:])
        )
        check(np.array_equal(z["paths"][:, -OLD:], g.transitions[:, -OLD:]))
    if split == "test":
        with np.load(ROOT / "results" / "thyme_books.npz") as z:
            for raw, label in (("clip24", "normalized_clip24"), ("distinct", "distinct")):
                for kind in ("nested", "free"):
                    j = menu().names.index(f"answer_prior_all_0_{raw}_{kind}")
                    v = z["values"][:, z["names"].tolist().index(label + "_" + kind)]
                    check(
                        np.allclose(v[..., :2], g.scores[:, 0, j])
                        and np.array_equal(v[..., 2:], g.extra[:, j][:, :, [0, 3, 4]])
                    )
        check(g.count.sum(0).tolist() == [1800, 854, 328])
        j = np.flatnonzero(menu().full)[0]
        check(g.prices[:, 0, j, 3].sum() == 110861 and g.prices[:, 0, j, 4].sum() == 28939440)


def main(split, action):
    check(split in ("val", "test") and action in ("export", "verify", "choose", "replay"))
    check_seals(
        "CRESS-GRADE-PLAN",
        "CRESS-GRADE-CODE",
        "CRESS-ORDER-CODE",
        "CRESS-FINISH-CODE",
        "CRESS-ACCESS-CODE",
        "CRESS-" + split.upper() + "-COMMITTED",
        "CRESS-" + split.upper() + "-ORDERS",
        "POPPY-FITTED",
        "POPPY-TARGET-CODE",
        "POPPY-" + split.upper() + "-TARGETS",
        "POPPY-GRADE-CODE",
        "VERBENA-PRICE-CODE",
    )
    if split == "test":
        check_seals("CRESS-SELECTED", "THYME-BOOKS", "POPPY-GRADED")
        selected()
    if action in ("export", "verify"):
        from .poppy_inputs import bundle

        values = []
        ids = []
        inherited_names = None
        items = zip(
            books(split),
            read(split + "_targets"),
            table(split + "_commit"),
            table(split + "_orders"),
            bundle(split),
            strict=True,
        )
        for (r, run, records), t, info, orders, roster in items:
            old, data = aggregate(r, run, records, t, info, orders, roster)
            if inherited_names is None:
                inherited_names = old
            check(inherited_names == old)
            values.append(data)
            ids.append(int(r["book"]))
            if len(ids) % 5 == 0:
                print("verified", split, len(ids), flush=True)
        payload = dict(
            books=np.asarray(ids),
            inherited=inherited_names,
            names=menu().names,
            billing=BILL,
            groups=GROUPS,
            metrics=OUTPUT,
            change=CHANGE,
            **{k: np.stack([v[k] for v in values]) for k in values[0]},
        )
        del values
        g = unpack(payload, split)
        old_check(g, split)
        out = path_for(split)
        if action == "verify":
            check(out.exists())
        print("verified", split, action, save(out, payload), out.stat().st_size)
        return
    g = load(split)
    old_check(g, split)
    if action == "choose":
        check(split == "val")
        write("cress_choice", choose(g))
    else:
        selected()
    print("verified", split, action, len(g.names), g.count.sum(0).tolist())


if __name__ == "__main__":
    main(*sys.argv[1:])
