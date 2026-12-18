"""Exact scope of a guarantee and all book-paired checks for placement."""

import numpy as np

from .acacia_decision import LAST
from .azalea_compare import compare, weights
from .dogwood import BASES, FILTERS, MOVES, POLICY, READERS
from .guten import WIDTHS, check
from .sycamore_pair import distinct


def inspect(p, g):
    check(np.array_equal(p["books"], g["books"]))
    n = len(p["books"])
    for k, shape in (
        ("counts", (20,)),
        ("eligible", (20, 3)),
        ("strict", (20, 3)),
        ("choices", (39, 3)),
        ("words", (39, 3)),
        ("sha", (32,)),
    ):
        check(p[k].shape == (n, 30, *shape))
    check(g["hit"].shape == (n, 30, len(READERS), 3))
    check(g["possible"].shape == (n, 30, len(FILTERS), 3))
    for k in ("hit", "possible"):
        a = g[k]
        check(a.dtype == np.dtype(bool) and np.all(a[..., :-1] <= a[..., 1:]))
    check(np.all((p["counts"] > 0) == np.all(p["eligible"] > 0, -1)))
    check((p["counts"] >= 0).all() and (p["counts"][..., :14] > 0).all())
    check((p["strict"] >= 0).all() and (p["strict"] <= p["eligible"]).all())
    check((p["counts"][..., ::2] <= p["counts"][..., 1::2]).all())
    check((p["words"] >= 0).all() and (p["words"] <= WIDTHS).all())
    check((g["possible"] <= (p["counts"] > 0)[..., None]).all())
    check(np.all(g["possible"][:, :, ::2] <= g["possible"][:, :, 1::2]))
    for j in range(len(MOVES)):
        b = g["hit"][:, :, -len(BASES) + j // 4]
        top = g["possible"][:, :, j // 2]
        check(np.all(b <= g["hit"][:, :, j]) and np.all(g["hit"][:, :, j] <= top))
        check(np.all((top & ~b) <= (p["strict"][:, :, j // 2] > 0)))


def limits(p, g):
    inspect(p, g)
    rows = []
    n = len(p["books"]) * 30
    for i, label in enumerate(FILTERS):
        count = p["counts"][..., i]
        for j, width in enumerate(WIDTHS):
            eligible = p["eligible"][:, :, i, j]
            strict = p["strict"][:, :, i, j]
            z = g["possible"][:, :, i, j]
            b = g["hit"][:, :, -len(BASES) + i // 2, j] if i < 14 else None
            rows.append(
                dict(
                    condition=label,
                    width=width,
                    n=n,
                    feasible=int((count > 0).sum()),
                    multiple=int((count > 1).sum()),
                    triples=int(count.sum()),
                    max_triples=int(count.max()),
                    alternatives=int((eligible > 1).sum()),
                    options=int(eligible.sum()),
                    strict=int((strict > 0).sum()),
                    better_options=int(strict.sum()),
                    available=int(z.sum()),
                    original=int(b.sum()) if b is not None else -1,
                    room=int((z & ~b).sum()) if b is not None else -1,
                )
            )
    return rows


def summary(p, g):
    rows = []
    n = len(p["books"]) * 30
    for i, k in enumerate(READERS):
        m = i < len(MOVES)
        base = len(READERS) - len(BASES) + i // 4 if m else len(READERS) - len(BASES)
        for j, w in enumerate(WIDTHS):
            a = g["hit"][:, :, i, j]
            b = g["hit"][:, :, base, j]
            top = g["possible"][:, :, i // 2, j] if m else None
            rows.append(
                dict(
                    method=k,
                    width=w,
                    n=n,
                    anchor=READERS[base],
                    protected=int(m),
                    hits=int(a.sum()),
                    original=int(b.sum()),
                    gain=int((a & ~b).sum()),
                    loss=int((b & ~a).sum()),
                    maximum=int(top.sum()) if m else -1,
                    words=int(p["words"][:, :, i, j].sum()),
                    changed=int((p["choices"][:, :, i, j] != p["choices"][:, :, base, j]).sum()),
                )
            )
    return rows


def paired(g, acacia, earlier=None):
    check(np.array_equal(g["books"], acacia["books"]))
    names = acacia["methods"].tolist()
    totals = g["hit"].sum(1)
    w = weights(len(totals))
    primary = READERS.index(POLICY)
    direct = list(range(42)) + [names.index(LAST + "__independent")]
    preceding = acacia["hit"].sum(1)
    check(
        np.array_equal(
            g["hit"][:, :, READERS.index("base__original")],
            acacia["hit"][:, :, 3 * int(acacia["pick"]) + 2],
        )
    )
    check(
        np.array_equal(
            g["hit"][:, :, READERS.index("base__corrected")],
            acacia["hit"][:, :, names.index(LAST + "__coupled")],
        )
    )
    rows = []

    def pool(tag, pairs, selected=primary):
        labels = []
        values = []
        for methods, y in pairs:
            labels.extend(methods)
            values.append(y)
        check(len(set(labels)) == len(labels) and READERS[selected] not in labels)
        a = np.concatenate(values, axis=1)
        keep = distinct(a)
        out = compare(
            w, tag, READERS[selected], totals[:, selected], [labels[j] for j in keep], a[:, keep]
        )
        for r in out:
            r["distinct"] = r["methods"]
            r["methods"] = len(labels)
        rows.extend(out)

    def new(ix):
        return [READERS[i] for i in ix], totals[:, ix]

    def old(ix):
        return ["acacia." + names[i] for i in ix], preceding[:, ix]

    for j in range(len(MOVES)):
        k = len(READERS) - len(BASES) + j // 4
        pool("own_anchor", [new([k])], j)
    for k, tag in enumerate(READERS):
        if k != primary:
            pool(tag, [new([k])])
    others = new([j for j in range(len(READERS)) if j != primary])
    full = old(list(range(93)))
    base = old(direct)
    pool("free", [new([len(MOVES) + i for i in range(4)])])
    pool("new_other", [others])
    pool("acacia_direct", [base])
    pool("acacia_all", [full])
    if earlier is not None:
        previous, y = earlier
        ix = [i for i, k in enumerate(previous) if not k.endswith(".unprotected")]
        prior = ([previous[i] for i in ix], y[:, ix])
        pool("registered", [prior, base])
        pool("all_other", [prior, full, others])
        pool("including_unprotected", [earlier, full, others])
    return rows
