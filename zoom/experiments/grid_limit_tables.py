"""Compute and cross-check 510 short grids and a uniform bound above 256 nodes."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.grid_limit import COARSE, KINDS, PROBE, analytic, enclosed, envelope, limiting
from src.response_audit import BINS, CAP, HOME, check, stamp
from src.tulip import digest
from src.velocity_store import check_seals

from .response_io import emit, rows, save, tables
from .response_tables import original

FOLDER = HOME / "bounds"
BASIS = RESULTS / "response_grid_basis.npz"
BOUNDS = RESULTS / "response_grid_envelopes.npz"


def interval(c):
    if c.shape != (BINS, 9) or c.dtype != np.float64:
        raise ValueError("Nine coefficients for each gap required")
    limits, raw = envelope(c)
    reference = limiting(c)
    enclosed(limits, reference)
    return dict(lower=limits[0], upper=limits[1], limit=reference, **raw)


def bounds(basis, act):
    values = {}
    check(set(basis) == set(KINDS) and np.array_equal(basis["grid"], analytic()))
    report = []
    for k in KINDS:
        a = interval(basis[k])
        values.update({k + "_" + s: v for s, v in a.items()})
        report.append(
            dict(
                velocity=k,
                n=BINS,
                maximum_lipschitz=a["lipschitz"].max(),
                second_lo=a["second_lo"].min(),
                second_hi=a["second_hi"].max(),
                tolerance=a["guard"].max(),
                radius_lo=a["perturb_lo"].min(),
                radius_hi=a["perturb_hi"].max(),
                max_width=(a["upper"] - a["lower"]).max(),
                limit_key=stamp({"mass": a["limit"]}),
            )
        )
    save(BOUNDS, values, act)
    emit("grid_bounds", report, act)
    return values


def file(kind):
    return FOLDER / (kind + "_tables.npz")


def content(order0, kind, old, flow, limits):
    info, timing, tab = {}, {}, {}
    endpoint = limits[kind + "_limit"]
    check(set(order0) == set(COARSE + PROBE) and len(order0) == len(COARSE + PROBE))
    for n in order0:
        t = clock()
        label = kind + str(n)
        v = flow.lookup(n, kind == "draw")
        duration = clock() - t
        check(
            v.dtype == np.float64
            and v.shape == (BINS,)
            and v[0] > 0
            and (v >= 0).all()
            and (v <= 1).all()
        )
        if label in old:
            check(np.array_equal(v, old[label]), label)
        ok = dict(min_left="", min_right="")
        if n in PROBE:
            ok = enclosed((limits[kind + "_lower"], limits[kind + "_upper"]), v)
        info[n] = dict(
            kind=kind,
            grid=n,
            overlap=int(label in old),
            bounded=int(n in PROBE),
            **ok,
            gap_count=len(v),
            minimum=v.min(),
            maximum=v.max(),
            limit_sup=float(abs(v - endpoint).max()),
            values=stamp({"mass": v}),
        )
        timing[n] = dict(kind=kind, grid=n, seconds=duration)
        tab[n] = v
        if n in PROBE or n % 32 == 0:
            print(kind, n, round(duration, 4), info[n]["limit_sup"], flush=True)
    order = sorted(info)
    data = dict(
        nodes=np.array(order + [-1], dtype="i"),
        mass=np.vstack([tab[n] for n in order] + [endpoint]),
    )
    return data, [info[n] for n in order], [timing[n] for n in order]


def read(kind):
    path = file(kind)
    table = next(r for r in rows("response_grid_files") if r["velocity"] == kind)
    check(table["sha"] == digest(path))
    with np.load(path, allow_pickle=False) as z:
        a = dict(z)
    check(table["key"] == stamp(a))
    check(list(a["nodes"]) == list(COARSE + PROBE) + [-1])
    check(a["mass"].shape == (len(a["nodes"]), BINS))
    return dict(zip(a["nodes"], a["mass"], strict=True))


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "GRID-LIMIT-PLAN",
        "GRID-LIMIT-BOUND-PLAN",
        "GRID-LIMIT-CODE",
        "RESPONSE-AUDIT-GATE",
        "RESPONSE-AUDIT-TABLES",
        "RESPONSE-AUDIT-CORE",
    )
    if act != "export":
        check_seals("GRID-LIMIT-TABLES")
    if act == "replay":
        with np.load(BASIS, allow_pickle=False) as z:
            basis = dict(z)
        limits = bounds(basis, act)
        print("reconstructed", len(limits), flush=True)
        return
    FOLDER.mkdir(exist_ok=True, parents=True)
    flow, _ = original()
    double = flow.coefficients(np.linspace(0, CAP, BINS, dtype="f")).astype("d")
    basis = dict(draw=double, grid=analytic())
    save(BASIS, basis, act)
    limits = bounds(basis, act)
    old = tables()
    ledger, latency, receipt = [], [], []
    order = COARSE + PROBE
    for kind in KINDS:
        a, log, times = content(order if act == "export" else order[::-1], kind, old, flow, limits)
        save(file(kind), a, act)
        receipt.append(
            dict(velocity=kind, key=stamp(a), sha=digest(file(kind)), count=len(a["nodes"]))
        )
        ledger.extend(log)
        latency.extend(times)
    check(len(ledger) == 532 and sum(r["overlap"] for r in ledger) == 22)
    emit("grid_files", receipt, act)
    emit("grid_tables", ledger, act)
    emit("grid_clocks_" + act, latency, "export")


if __name__ == "__main__":
    run(sys.argv[1])
