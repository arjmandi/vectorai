"""Measure the unchanged top-five search over ArguAna. No relevance labels here."""

import gc
import json
import time

import numpy as np

from src.argument_data import D, N, K, N_QUERY, N_DOC, HOME, load, save
from src.argument_score import METHODS, augment, check, direct, geometry, normalized, sample_check
from src.data import ROOT
from src.edge_data import digest
from src.vertex_study import verify

MODES = ("direct", "raw", "six")
EVERY = 101
BATCH = 64
SEALS = (
    "ARGUMENT",
    "ARGUMENT-ENCODER",
    "ARGUMENT-INPUTS",
    "ARGUMENT-ENCODED",
    "ARGUMENT-READ",
    "GAUGE-READ",
)


def file(name):
    if name not in METHODS:
        raise ValueError("Unexpected method")
    return HOME / ("read-" + name + ".npz")


def record(name, seal, table, m):
    path = file(name)
    tmp = path.with_suffix(".stage.npz")
    payload = {k: v[:m] for k, v in table.items()}
    check(payload["ids"], payload["cost"], N_DOC)
    np.savez(tmp, **payload, seal=np.array(seal))
    tmp.replace(path)


def resume(name, seal):
    table = dict(
        ids=np.empty((N_QUERY, K), "<u2"),
        cost=np.empty((N_QUERY, K)),
        checked=np.zeros(N_QUERY, "i"),
        delta=np.zeros(N_QUERY),
        seconds=np.zeros(N_QUERY),
        coverage=np.ones(N_QUERY),
        survivors=np.full(N_QUERY, N_DOC, dtype=int),
    )
    if not file(name).is_file():
        return table, 0
    with np.load(file(name), allow_pickle=False) as t:
        n = len(t["ids"])
        if str(t["seal"]) != seal or not 1 <= n <= N_QUERY:
            raise ValueError("An existing trial requires separate inputs")
        for k, v in table.items():
            if v[:n].shape != t[k].shape or v.dtype != t[k].dtype:
                raise ValueError("Changed observation")
            v[:n] = t[k]
    check(table["ids"][:n], table["cost"][:n], N_DOC)
    return table, n


def official(m, z, adaptive):
    import colbandit as cb
    from colbandit.core import _l2_normalize, _to_f32

    q = _l2_normalize(_to_f32(z))
    if adaptive:
        return cb.colbandit_flat(
            q,
            m._i8,
            m._f32,
            m._inv,
            m._offsets,
            m._sum_i8,
            K=K,
            K_margin=5,
            alpha_ef=0.2,
            delta=0.01,
            n_threads=1,
            rng_seed=42,
            docs_packed=m._packed,
        )
    return cb.full_maxsim(q, m._packed, K=K, n_threads=1)


def run(name, seal, ask, x, p, book):
    table, n = resume(name, seal)
    for i in range(n, N_QUERY):
        z = ask[i]
        t = time.perf_counter_ns()
        if book is None:
            y = direct(z, x, p)
            ids = np.argsort(-y, kind="stable")[:K]
            cost = N - y[ids]
            stats = {}
        else:
            ids, cost, stats = official(book, z, name.endswith("_adaptive"))
        table["seconds"][i] = (time.perf_counter_ns() - t) * 1e-9
        table["ids"][i] = ids
        table["cost"][i] = cost
        if name.endswith("_adaptive"):
            table["coverage"][i] = stats["coverage"] / 100.0
            table["survivors"][i] = stats["survived"]
        if i % EVERY == 0:
            if book is None:
                exact, delta = sample_check(z, x, p, ids, y)
                table["checked"][i] = 1 if exact else -1
                table["delta"][i] = delta
            elif name.endswith("_adaptive"):
                original, dist = book.search(z, k=K)
                np.testing.assert_array_equal(original, ids)
                np.testing.assert_array_equal(dist, cost)
                table["checked"][i] = 1
        if (i + 1) % BATCH == 0 or i + 1 == N_QUERY:
            record(name, seal, table, i + 1)
            print(name, i + 1, N_QUERY, round(table["seconds"].sum(), 3), flush=True)
    table, n = resume(name, seal)
    verified = table["checked"]
    if (
        n != N_QUERY
        or np.any(table["seconds"] <= 0)
        or np.any((table["coverage"] <= 0) | (table["coverage"] > 1.00001))
        or np.any((table["survivors"] < K) | (table["survivors"] > N_DOC))
        or (not name.endswith("_packed") and np.count_nonzero(verified) != len(range(0, n, EVERY)))
    ):
        raise ArithmeticError("Unexpected bill")
    return dict(
        method=name,
        n=n,
        seconds=table["seconds"].sum(),
        median=np.median(table["seconds"]),
        coverage=table["coverage"].mean(),
        survivors=table["survivors"].mean(),
        checked=np.count_nonzero(verified),
        different=int(np.sum(verified < 0)),
        maximum=table["delta"].max(),
        sha256=digest(file(name)),
    )


def compute(mode, rawq, rawx, p, seal):
    import colbandit as cb
    from colbandit.core import _l2_normalize, _to_f32

    t = time.perf_counter()
    if mode == "direct":
        ask = normalized(rawq)
        x = normalized(rawx)
    elif mode == "raw":
        ask, x = rawq, rawx
    else:
        ask, x = augment(rawq), augment(rawx)
    transform = time.perf_counter() - t
    if mode == "direct":
        for i in range(0, N_DOC, 97):
            j = slice(p[i], p[i + 1])
            np.testing.assert_array_equal(x[j], _l2_normalize(_to_f32(rawx[j])))
        np.testing.assert_array_equal(ask, _l2_normalize(_to_f32(rawq)))
        index = None
        packed = prepare = 0
        flat = x.nbytes + p.nbytes
        methods = ("direct",)
    else:
        t = time.perf_counter()
        index = cb.ColBandit()
        index.index([x[a:b] for a, b in zip(p[:-1], p[1:], strict=True)])
        prepare = time.perf_counter() - t
        if (
            index.depth != ask.shape[2]
            or index.n_docs != N_DOC
            or not np.array_equal(index._offsets, p)
            or (
                index.alpha_ef,
                index.M,
                index.delta,
                index.n_threads,
                index.rng_seed,
                index.exact_rescore,
            )
            != (0.2, 5, 0.01, 1, 42, True)
        ):
            raise ValueError("Changed public defaults")
        packed = sum(x.nbytes for x in index._packed)
        flat = sum(
            x.nbytes for x in (index._i8, index._f32, index._offsets, index._inv, index._sum_i8)
        )
        methods = (mode + "_packed", mode + "_adaptive")
        del x
        x = None
        gc.collect()
    setup = dict(
        mode=mode,
        width=ask.shape[2],
        transform=transform,
        prepare=prepare,
        packed=packed,
        flat=flat,
    )
    print("prepared", mode, setup, flush=True)
    return setup, [run(name, seal, ask, x, p, index) for name in methods]


def main():
    from src.gauge_backend import release

    meta = release()
    for name in SEALS:
        verify(name + ".sha256")
    seal = json.dumps(
        dict(release=meta, inputs={k: digest(ROOT / (k + ".sha256")) for k in SEALS}),
        sort_keys=True,
    )
    rawq = load("query")
    rawx, p = load("document")
    if rawq.shape != (N_QUERY, N, D) or rawx.shape[1] != D or len(p) != N_DOC + 1:
        raise ValueError("Incompatible panel")
    diag = [dict(side=k, **geometry(v)) for k, v in (("query", rawq), ("document", rawx))]
    charges, rows = [], []
    for mode in MODES:
        setup, work = compute(mode, rawq, rawx, p, seal)
        charges.append(setup)
        rows.extend(work)
        gc.collect()
    if tuple(r["method"] for r in rows) != METHODS:
        raise ValueError("Missing method")
    for name, tab in (
        ("hardware", [meta]),
        ("geometry", diag),
        ("charges", charges),
        ("work", rows),
    ):
        save(name, tab)
    print("verified", len(rows), sum(int(r["n"]) for r in rows), flush=True)


if __name__ == "__main__":
    main()
