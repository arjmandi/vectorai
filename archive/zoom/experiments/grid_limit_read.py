"""Unlabeled grid sweep and enclosure witnesses. No source text is opened."""

import sys
from time import perf_counter as clock

import numpy as np

from src.grid_limit import KINDS, PROBE
from src.grid_limit_question import possible, project, scores, verify
from src.grid_limit_read import bands, modes, predictions
from src.response_audit import BOOKS, HOME, SOLVERS, SOURCES, WRITE, check, lookup_score, stamp
from src.response_display import Method
from src.tulip import digest
from src.velocity_store import check_seals

from .grid_limit_tables import BOUNDS, FOLDER, read
from .response_io import emit, rows, save, tables
from .response_read import fetch, guard, heads


def path(b, w):
    check(b in BOOKS and w in SOURCES)
    return FOLDER / f"{b}_{w}.npz"


def prior(b):
    meta = next(r for r in rows("response_predictions") if int(r["book"]) == b)
    old = HOME / f"{b}_forecast.npz"
    check(meta["sha"] == digest(old))
    with np.load(old, allow_pickle=False) as z:
        return dict(zip(z["labels"], z["orders"][:, :, :3], strict=True))


def masks(ask, mem, tables0, codes, rotation):
    bounded = bands(ask, mem, tables0)
    forecast = []
    panel = {}
    for s in KINDS:
        for t in WRITE:
            c = project(codes[t], rotation)
            box = scores(bounded[s], c)
            keep = possible(box)
            panel[s, t] = c[1], box, keep
            forecast.append(np.packbits(keep, axis=1))
    return bounded, np.stack(forecast), panel


def differences(panel, status, b, w):
    for (s, t), (_, (low, high), keep) in panel.items():
        count = keep.sum(axis=1)
        n, m = keep.shape
        guard = status[s, t]
        check(len(guard) == len(PROBE) + 1)
        yield dict(
            book=b,
            writer=w,
            velocity=s,
            address=t,
            n=n,
            paragraphs=m,
            fine_tables=len(guard),
            scores_checked=len(guard) * n * m,
            lower_slack=min(guard),
            maximum_span=float(np.max(high - low)),
            mean_span=float((high - low).mean()),
            minimum=int(count.min()),
            maximum=int(count.max()),
            total=int(count.sum()),
            fixed_set=int((count == 3).sum()),
            bound=stamp({"possible": keep}),
        )


def predict(b, w, ask, inv, mass, limits, rot, old, act):
    start = clock()
    mem = heads(fetch(b, w, inv))
    codes = {t: fetch(b, w + "_" + t + "_packed", inv)["code"] for t in WRITE}
    shape = codes["direct"].shape
    check(shape == codes["draw33"].shape and shape[0] < 65536)
    bound, safe, panel = masks(ask, mem, limits, codes, rot)
    status = {k: [] for k in panel}
    ready = clock()
    output = []
    names = []
    repeated = 0
    pilot = act == "pilot"
    # Regroup the computations in the second pass without changing source row boundaries.
    for s, k, y in predictions(
        ask, mem, mass, bound, block=12 if act == "verify" else 16, pilot=pilot
    ):
        name = "direct" if k == 0 else s + str(k)
        names.append(name)
        selections = []
        for t in WRITE:
            x = lookup_score(y, codes[t], rot)
            check(x.shape == (len(ask["ptr"]) - 1, shape[0]) and np.isfinite(x).all())
            take = np.argsort(-x, axis=1, kind="stable")[:, :3].astype(np.uint16)
            if k in PROBE or k == -1:
                off, box, _ = panel[s, t]
                status[s, t].append(verify(y, x, off, box, take))
            if name in SOLVERS:
                key = Method(w, t, name, "packed").name()
                check(np.array_equal(old[key], take), b, key)
                repeated += 1
            selections.append(take)
        output.append(np.stack(selections))
    costs = dict(book=b, writer=w, setup=ready - start, read=clock() - ready)
    check(len(names) == len(modes(pilot)) and repeated == (14 if pilot else 46))
    values = dict(ordered=np.stack(output), names=np.asarray(names), possible=safe)
    target = path(b, w)
    if not pilot:
        save(target, values, act)
    receipt = dict(
        book=b,
        writer=w,
        actions=len(names) * len(WRITE),
        questions=len(ask["ptr"]) - 1,
        paragraphs=shape[0],
        verified=repeated,
        key=stamp(values),
        sha=digest(target) if not pilot else "",
    )
    return receipt, list(differences(panel, status, b, w)), costs


def run(act):
    check(act in ("export", "verify", "pilot"))
    check_seals(
        "GRID-LIMIT-PLAN",
        "GRID-LIMIT-BOUND-PLAN",
        "GRID-LIMIT-CODE",
        "GRID-LIMIT-TABLES",
        "GRID-LIMIT-TABLES-AGAIN",
        "RESPONSE-AUDIT-GATE",
        "RESPONSE-AUDIT-TABLES",
        "RESPONSE-READ-CODE",
        "RESPONSE-WRITTEN",
        "RESPONSE-REWRITE",
        "RESPONSE-READ",
        "RESPONSE-REPLAY",
        "RESPONSE-AUDIT-CORE",
    )
    if act != "pilot":
        check_seals("GRID-LIMIT-READ-CODE")
    if act == "verify":
        check_seals("GRID-LIMIT-READ")
    guard()
    inv = {(int(x["book"]), x["label"]): x for x in rows("response_files")}
    mass = {k: read(k) for k in KINDS}
    with np.load(BOUNDS, allow_pickle=False) as z:
        limits = dict(z)
    rot = tables()["rotation"]
    inputs, values, costs = [], [], []
    for b in BOOKS:
        old = prior(b)
        ask = fetch(b, "ask", inv)
        for w in SOURCES:
            r, s, c = predict(b, w, ask, inv, mass, limits, rot, old, act)
            inputs.append(r)
            values.extend(s)
            costs.append(c)
            print(
                act,
                b,
                w,
                r["actions"],
                r["verified"],
                sum(a["fixed_set"] for a in s),
                round(c["setup"] + c["read"], 3),
                r["key"][:12],
                flush=True,
            )
            if act == "pilot":
                return
    check(len(values) == 64 and len(inputs) == 16 and sum(r["n"] for r in values) == 406 * 16)
    emit("grid_forecasts", inputs, act)
    emit("grid_checks", values, act)
    emit("grid_read_" + act, costs, "export")


if __name__ == "__main__":
    run(sys.argv[1])
