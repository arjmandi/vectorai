"""Accumulate frozen decisions and reconstruct multiply counts, without reading truth."""

from collections import defaultdict

import numpy as np

from .hornbeam import DEPTHS, MENU, METHODS, RATES, Patch, cost, key
from .hornbeam_audit import collection
from .pine_data import chunks
from .poplar import FULL, layout
from .poplar import MENU as BEFORE
from .rowan import check
from .tamarind import fingerprint

CONTROLS = (FULL, *(("heat", r, "both") for r in RATES))


def inputs(stage, book, prior):
    d = book.data
    n = len(prior["ask"])
    check(n == (32 if stage == "pilot" else 2048))
    check(np.array_equal(d.addr[:n], prior["addr"]) and np.array_equal(d.ask[:n], prior["ask"]))
    docs, addr = collection(d.passage, prior["addr"], stage == "pilot")
    first = docs.ptr[addr]
    lengths = np.diff(docs.ptr)[addr]
    return n, docs, first, lengths


def geometry(stage, book, prior, depth):
    n, docs, first, lengths = inputs(stage, book, prior)
    seen = np.zeros(n, bool)
    for ix in chunks(book.data.lengths[:n]):
        p = book.data.batch(ix)
        v = book.inputs(ix, p)
        check(not seen[ix].any())
        seen[ix] = True
        routes = []
        for r in RATES:
            path = layout(p, v, "heat", r)
            patch = Patch.make(p, path, first[ix], lengths[ix], depth).verify(p, path, docs.ids)
            routes.append((r, path, patch))
        yield ix, p, v, routes
    check(seen.all())


def controls(prior, rate):
    return prior["answer"][BEFORE.index(("heat", rate, "both")), 1]


def describe(stage, book, prior, z):
    n, *_ = inputs(stage, book, prior)
    check(set(z) == {"ask", "addr", "answer", "sse"})
    for k in ("ask", "addr"):
        check(np.array_equal(z[k], prior[k]))
    check(z["answer"].shape == (len(MENU), n, 6) and z["sse"].shape == (len(MENU), n, 2))
    check(np.isfinite(z["answer"]).all() and np.isfinite(z["sse"]).all() and (z["sse"] >= 0).all())
    rows = []
    for depth in DEPTHS:
        work = [defaultdict(int) for _ in MENU]
        for ix, p, _, routes in geometry(stage, book, prior, depth):
            for rate, path, patch in routes:
                skip = patch.fallback
                for m in METHODS:
                    j = MENU.index((depth, rate, m))
                    a = z["answer"][j, ix]
                    v = controls(prior, rate)[ix]
                    check(np.array_equal(a[skip], v[skip]) and not z["sse"][j, ix[skip]].any())
                    if m == "fresh":
                        check(not z["sse"][j, ix].any())
                    check((a[:, 0] == 0).all() and np.array_equal(a[:, 1:3], np.rint(a[:, 1:3])))
                    check((a[:, 2] - a[:, 1] <= 30).all() and p.surviving(path.keep, a).all())
                    bill = cost(p, path, patch, depth, m)
                    base = BEFORE.index(("heat", rate, "both"))
                    for q in ("", "padded_"):
                        check(np.array_equal(bill[q + "baseline"], prior[q + "mac"][base, ix]))
                        check(np.array_equal(bill[q + "full"], prior[q + "full"][base, ix]))
                    bill.update(
                        skipped=patch.removed,
                        receivers=patch.live & ~skip[:, None],
                        trimmed=skip,
                        changed=(v[:, 1:3] != a[:, 1:3]).any(1),
                        scores=(v[:, 3:] != a[:, 3:]).any(1),
                    )
                    for k, u in bill.items():
                        work[j][k] += int(u.sum())
        for rate in RATES:
            for m in METHODS:
                j = MENU.index((depth, rate, m))
                a, v = z["answer"][j], controls(prior, rate)
                residual = z["sse"][j].sum(0, dtype=np.float64)
                rows.append(
                    dict(
                        stage=stage,
                        arm=key(depth, rate, m),
                        depth=depth,
                        rate=rate,
                        method=m,
                        pairs=n,
                        **dict(work[j]),
                        peak_score=float(np.abs(a[:, 3:] - v[:, 3:]).max()),
                        state_error=float(residual[0]),
                        context_error=float(residual[1]),
                        answers=fingerprint(a),
                        errors=fingerprint(z["sse"][j]),
                    )
                )
    check([r["arm"] for r in rows] == [key(*a) for a in MENU])
    return rows
