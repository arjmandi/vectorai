"""Prepare the token comparison and calibrate its four readings on the common training block."""

import gc
import json
from hashlib import sha256
from time import perf_counter

import numpy as np

from src.beacon import locate, require
from src.chime_fit import paid_features, positions
from src.data import CACHE
from src.gather import VIEWS, Map, Tokens, direct, extra, lexical, normalized, pack
from src.gather_model import HOME, Models
from src.nearby import selected
from src.velocity_store import check_seals

from .common import write
from .nearby_data import BANK, file_digest, shrink, training
from .nearby_fit import fit


def encode(panel, stream):
    require(panel in ("tune", "check", "test", "adv"), "No such collection")
    model = Map()
    ids = stream.addresses
    if panel == "tune":
        rows = np.arange(len(ids))
    else:
        with np.load(CACHE / "checks" / f"{panel}-input.npz") as f:
            rows = f["rows"]
    with np.load(BANK / f"{panel}_query.npz") as f:
        idsq, ptr = shrink(f["ids"], f["ptr"], rows)
        a, _ = shrink(f["x"], f["ptr"], rows)
        require(
            np.array_equal(idsq, stream.question) and np.array_equal(ptr, stream.qp),
            "New question tokens",
        )
    t = perf_counter()
    q, g = model.forward(a, True)
    tq = perf_counter() - t
    del a
    with np.load(BANK / f"{panel}_doc.npz") as f:
        require(
            np.array_equal(f["ids"], stream.document) and np.array_equal(f["ptr"], stream.dp),
            "New document tokens",
        )
        a = f["x"]
    t = perf_counter()
    d = model.forward(a)
    codes = pack(d)
    td = perf_counter() - t
    del a
    t = perf_counter()
    dp = normalized(codes)
    tr = perf_counter() - t
    err = np.linalg.norm(d - dp, axis=1)
    require(err.max() < np.sqrt(64) / 127 + 1e-5, "Document error bound")
    return (
        Tokens(q, g, ptr, d, stream.dp),
        Tokens(q, g, ptr, dp, stream.dp),
        dict(
            panel=panel,
            requests=len(ids),
            passages=len(ids) * 8,
            document_positions=len(d),
            query_positions=len(q),
            bytes=codes.nbytes,
            write=td,
            restore=tr,
            project=tq,
            median_error=np.median(err),
            max_error=err.max(),
            weights=sha256(codes.tobytes()).hexdigest(),
        ),
    )


def measures(panel, y, stream):
    ids = stream.addresses
    old, tok, stats = encode(panel, stream)
    t = perf_counter()
    base = old.analyze(y, ids, "single")[:, :, 0]
    elapsed = perf_counter() - t
    del old
    t = perf_counter()
    features = tok.analyze(y, ids)
    seconds = perf_counter() - t
    current = features[:, :, 0]
    peak = 0.0
    # Compare using a separate direct solver and permute the document without moving the question.
    shifts = []
    rng = np.random.default_rng(180670)
    for k in rng.permutation(ids.size)[:64]:
        i, j = divmod(int(k), 8)
        m = ids[i, j]
        qs = slice(*tok.qp[i : i + 2])
        ds = slice(*tok.dp[m : m + 2])
        x = tok.q[qs] @ tok.d[ds].T
        a, b = y["head"][i, j, :2].astype(int)
        dense = direct(x, tok.g[qs], a, b)
        peak = max(peak, np.max(abs(features[i, j] - dense)))
        random = direct(x[:, rng.permutation(x.shape[1])], tok.g[qs], a, b)
        from src.gather import BASE, JOINT

        require(
            np.max(abs(dense[:BASE] - random[:BASE])) < 2e-6,
            "Order changed a single-word measurement",
        )
        shifts.append(np.mean(abs(dense[-JOINT::7] - random[-JOINT::7])))
    require(peak < 1.0e-4, "Dense response differs")
    v = np.diff(tok.qp)
    error = abs(current - base)
    upper = 7 * np.add.reduceat(tok.g, tok.qp[:-1]) * stats["max_error"]
    require(v.min() > 0 and np.all(error <= upper[:, None] + 1.0e-4), "MaxSim approximation bound")
    stats.update(
        unquantized_seconds=elapsed,
        all_seconds=seconds,
        mean_score_error=np.mean(error),
        max_score_error=error.max(),
        top_changed=(base.argmax(1) != current.argmax(1)).sum(),
        reference_error=peak,
        shuffled=np.mean(shifts),
        record=sha256(features.tobytes()).hexdigest(),
    )
    return features, stats


def learn(d, lex, features, view):
    n = len(d.source)
    local, shared = extra(d.y, lex, features, view)
    use = d.source[np.arange(n), locate(d.y)]
    yield "source", local, d.source.ravel()
    yield "shortfall", shared[use], d.shortfall[use]
    rows = d.paid_rows
    y = selected(d.y, rows)
    sites = local.reshape(n, 8, -1)[rows].reshape(len(rows) * 8, -1)
    yield (
        "paid",
        paid_features(y, sites, *positions(y), d.paid.reshape(-1, 7)),
        d.source[rows].ravel(),
    )


def run():
    check_seals(
        "GATHER-PLAN",
        "GATHER-FIELD-PLAN",
        "GATHER-FIT-CODE",
        "GATHER-FIT",
        "GATHER-CODE",
        "NEARBY-FIT",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    data = training()
    features, stats = measures("tune", data.y, data.streams)
    print("prepared", stats["all_seconds"], stats["top_changed"], flush=True)
    lex = lexical(data.y, data.streams)
    info = {}
    rows = []
    for view in VIEWS:
        for name, x, y in learn(data, lex, features, view):
            k = view + "-" + name
            rec = fit(x, y, name, HOME / (k + ".cbm"))
            info[k] = rec["sha"]
            rows.append(
                dict(
                    view=view,
                    target=name,
                    rows=len(x),
                    features=x.shape[1],
                    sample=data.digest,
                    **rec,
                )
            )
            print(view, name, len(x), round(rec["seconds"], 2), flush=True)
            del x, y
            gc.collect()
    file = HOME / "models.json"
    file.write_text(json.dumps(info, sort_keys=True, indent=2) + "\n")
    for v in VIEWS:
        Models(v)
    write("gather_prepare", [stats])
    write("gather_models", [dict(**r, inventory=file_digest(file)) for r in rows])


if __name__ == "__main__":
    run()
