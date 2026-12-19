"""Complete the support of paired article draws after live answers are closed."""

import numpy as np

from .amaranth import Dispatch, Reply
from .cashew import HOME
from .cashew_queue import code
from .guten import check
from .mango_stats import DRAWS, SEED
from .pansy import PRODUCT
from .pecan import Draws, bounds, verify
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals
from .yew_record import fingerprint


def groups(questions):
    check_seals("PECAN-GROUPS")
    (r,) = table("pecan_groups")
    f = HOME / "groups.npz"
    check(r["sha"] == digest(f) and r["question_hash"] == fingerprint(questions))
    with np.load(f) as z:
        check(set(z) == {"cluster"})
        g = z["cluster"]
    check(
        g.dtype.kind in "iu" and g.shape == (2048,) and np.array_equal(np.unique(g), np.arange(48))
    )
    return g


def panel(cluster, b):
    w = np.random.default_rng(SEED).multinomial(48, np.full(48, 1 / 48), DRAWS + 1)
    w[0] = 1
    n = w @ np.bincount(cluster)
    check(n[0] == 2048)
    return Draws.make(cluster, w, n * b // 2048)


def outside(b, s):
    return HOME / ("extra_" + code(b, s) + ".npz")


def name(b, s):
    return "pecan_live_" + code(b, s)


def reopen(b, s):
    check_seals("PECAN-LIVE-" + code(b, s).replace("_", "-"))
    (row,) = table(name(b, s) + "_audit")
    check(digest(outside(b, s)) == row["sha"])
    with np.load(outside(b, s)) as archive:
        return dict(archive)


def resume(reader, z):
    for k, v in (
        ("cost", reader.cost),
        ("p", reader.p),
        ("rank", reader.locator),
        ("prior", reader.prior),
    ):
        check(np.array_equal(z[k], v), k)
    paid = z["credit"] > 0
    used = np.zeros_like(paid)
    count = 0

    def closed(i, j):
        nonlocal count
        check(not used[i, j].any() and paid[i, j].all())
        use = slice(count, count + len(i))
        check(np.array_equal(z["asked"][use], i) and np.array_equal(z["ranked"][use], j))
        used[i, j] = True
        count += len(i)
        return Reply(z["raw"][i, j], z["peak"][i, j], z["paid_nonempty"][i, j])

    engine = Dispatch(reader, z["offers"]).run(closed, int(paid.sum()))
    check(np.array_equal(used, paid) and np.array_equal(engine.sizes, z["sizes"]))
    for k in ("depth", "order", "price", "credit"):
        check(np.array_equal(getattr(engine, k), z[k]), k)
    check(np.array_equal(engine.posterior[paid], z["posterior"][paid]))
    top = z["choices"][:, PRODUCT, 5:7].min(1)
    check(np.array_equal(engine.deliver(top, z["nonempty"]), z["chosen"]))
    return engine


def extend(engine, draws, issue):
    initial = engine.depth.copy()
    history = []
    receipt = []
    while True:
        i = draws.needed(engine.price, engine.depth, engine.cells)
        if not len(i):
            break
        j = engine.next[i]
        check((engine.offers[i] > 0).all())
        history.append((i.copy(), engine.depth[i], engine.cells[i]))
        receipt.append((i.copy(), j.copy()))
        engine.receive(i, j, issue(i, j))
    # Later bids observed during extension must respect every ceiling used.
    keys = np.minimum.accumulate(engine.price, axis=1)
    m = keys.shape[1]
    for i, k, cap in history:
        t = k[:, None] + np.arange(m)
        mask = t < engine.depth[i, None]
        actual = keys[i[:, None], np.minimum(m - 1, t)]
        check((actual[mask] <= cap[mask]).all())
    check(sum(len(i) for i, j in receipt) == int((engine.depth - initial).sum()))
    return receipt


def combine(m, k):
    return np.concatenate([t[k] for t in m]) if m else np.zeros(0, int)


def ledger(engine, receipts):
    out = dict(
        asked=combine(receipts, 0),
        ranked=combine(receipts, 1),
        sizes=np.array([len(i) for i, j in receipts], int),
    )
    for k in (
        "depth",
        "order",
        "price",
        "credit",
        "offers",
        "cells",
        "peak",
        "posterior",
        "raw",
        "score",
        "nonempty",
    ):
        v = getattr(engine, k)
        out[k] = np.where(np.isfinite(v), v, 0)
    return out


def certify(z, e, draws):
    paid = z["credit"] > 0
    seen = e["credit"] > 0
    n, m = seen.shape
    check((~paid | seen).all() and np.array_equal(seen.sum(1), e["depth"]))
    for k in ("credit", "peak", "posterior", "raw"):
        check(np.array_equal(z[k][paid], e[k][paid]))
    check(np.array_equal(z["paid_nonempty"][paid], e["nonempty"][paid]))
    check(np.array_equal(e["raw"][:, :, 6], z["cost"] * seen))
    step = np.arange(m) < z["depth"][:, None]
    check(np.array_equal(e["order"][step], z["order"][step]))
    check(np.array_equal(e["price"][step], z["price"][step]))
    check(np.array_equal(e["order"] >= 0, np.arange(m) < e["depth"][:, None]))
    check(np.array_equal(e["price"] > 0, np.arange(m) < e["depth"][:, None]))
    i, j = e["asked"], e["ranked"]
    added = np.zeros((n, m), int)
    np.add.at(added, (i, j), 1)
    check(np.array_equal(added, seen & ~paid) and len(i) == int(e["sizes"].sum()))
    # Expose only the known next bid for each unfinished row. No simulated
    # continuation is needed to certify that these prefixes cover every draw.
    full = np.c_[e["price"], np.zeros(n)]
    # Net trade utility can be negative. Nonpositive bids terminate the row.
    check(np.array_equal(e["offers"] > 0, e["cells"][:, 0] > 0))
    full[np.arange(n), e["depth"]] = np.maximum(0.0, e["offers"])
    check(not (e["offers"][e["depth"] == m] > 0).any())
    reach, calls = verify(draws, full, e["depth"])
    count = np.zeros(draws.weight.shape[1], int)
    np.add.at(count, draws.cluster, e["depth"])
    possible = np.minimum(draws.budget, draws.weight @ count)
    check(np.array_equal(reach, e["depth"]) and np.array_equal(calls, possible))
    check(np.array_equal(draws.visit(bounds(e["price"], e["depth"], e["cells"])), reach))
    return dict(
        n=n,
        allowed=int(draws.budget[0]),
        total=int(reach.sum()),
        extra=len(i),
        extra_questions=int((reach > z["depth"]).sum()),
        rounds=len(e["sizes"]),
        cells=int(z["cost"].size),
        full_tokens=int(z["cost"][seen].sum()),
        extra_tokens=int(z["cost"][seen & ~paid].sum()),
        saturated=int((calls < draws.budget).sum()),
        verified=int(calls.sum()),
        draws=len(calls) - 1,
    )
