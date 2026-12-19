"""Generate and validate the original second model's 22 lookup tables on this machine."""

import importlib
import sys
from time import perf_counter as clock

import numpy as np

from src.data import ROOT
from src.rays_data import FOLDER
from src.response_audit import (
    BINS,
    CAP,
    DRAWS,
    HOME,
    SOLVERS,
    SOURCES,
    address,
    check,
    decode,
    lookup_score,
    pool,
    probability,
    responses,
    stamp,
    table_set,
)
from src.tangent_data import load
from src.tulip import digest
from src.velocity_store import check_seals

from .response_io import emit, rows, save


def original():
    import torch

    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT.parent))
    try:
        modules = [
            importlib.import_module("bookfield.src." + k) for k in ("attention_flow", "memory")
        ]
    finally:
        sys.path.pop(0)
    flow, mem = modules
    check(
        flow.CAP == CAP
        and flow.BINS == BINS
        and flow.GATE == ROOT.parent / "bookfield/output/gate.npz"
    )
    return flow, mem


def build(flow, mem):
    table = {}
    costs = []
    for name in (*DRAWS, "rotation"):
        start = clock()
        if name == "rotation":
            out = mem.rotation()
        else:
            out = flow.lookup(int(name[4:]), name.startswith("draw"))
        elapsed = clock() - start
        table[name] = out
        costs.append(dict(table=name, seconds=elapsed))
        print(name, round(elapsed, 4), flush=True)
    table_set(table)
    return table, costs


def parity(flow, mem, table):
    # Reuse the fixed calibration source for numerical checks. No target book questions.
    source = ROOT.parent / "bookfield/tmp/glass-q.npy"
    pin = {r["name"]: r["sha256"] for r in rows("rays_inputs")}
    check(digest(source) == pin[source.name])
    q = np.load(source, mmap_mode="r")[:197].astype("d")
    mems = [load(FOLDER / f"fit-24-{i:02d}.npz")[SOURCES[1]] for i in range(12)]
    ptr = np.array([0, 5, 39, 95, 101, 197])
    result = responses(q, ptr, mems, table, SOLVERS, block=64)
    tests = []
    for name in SOLVERS:
        mode = "softmax" if name == "direct" else "ddim" if name.startswith("draw") else "grid"
        r = 33 if name == "direct" else int(name[4:])
        discrepancies = []
        y = []
        for i, m in enumerate(mems):
            k, b, v = (a.astype("d") for a in (m.k, m.b, m.v))
            z = q[:, i * 32 : (i + 1) * 32]
            logits = (z @ k.T) * (1 / np.sqrt(32.0)) + b
            w = flow.probability(logits, r, mode)
            ref = probability(logits.max(1, keepdims=True) - logits, table.get(name))
            discrepancies.append(float(np.max(abs(w - ref))))
            y.append(w @ v)
        a = pool(np.concatenate(y, axis=1), ptr)
        h = result.means[name]
        refcode = mem.pack((mem.unit(a) @ mem.rotation()).astype("f"))
        code = address(h, table["rotation"])
        refscore = mem.unit(a) @ mem.rotation() @ mem.unit(mem.coefficients(refcode)).T
        score = lookup_score(h, code, table["rotation"])
        err_response = float(abs(a - h).max())
        err_score = float(abs(score - refscore).max())
        check(max(discrepancies) == 0 and err_response < 1e-10 and err_score < 1e-9)
        check(
            np.array_equal(refcode, code)
            and np.array_equal(decode(code), mem.coefficients(refcode))
        )
        tests.append(
            dict(
                solver=name,
                rows=len(q),
                heads=12,
                gaps=len(q) * 12 * 256,
                worst_p=max(discrepancies),
                worst_mean=err_response,
                worst_score=err_score,
                packed_equal=int(np.array_equal(code, refcode)),
                positions=len(ptr) - 1,
            )
        )
    return tests


def run(act):
    check(act in ("export", "verify", "pilot"))
    check_seals("RESPONSE-AUDIT-PLAN", "RESPONSE-AUDIT-GATE", "RAYS-READY", "RAYS-INPUTS")
    if act != "pilot":
        check_seals("RESPONSE-AUDIT-CORE")
    HOME.mkdir(exist_ok=True, parents=True)
    flow, mem = original()
    table, costs = build(flow, mem)
    tests = parity(flow, mem, table)
    if act == "pilot":
        print(len(tests), max(x["worst_mean"] for x in tests), max(x["worst_score"] for x in tests))
        return
    report = [
        dict(
            table=k,
            rows=len(x),
            bytes=x.nbytes,
            smallest=float(np.min(x)),
            largest=float(np.max(x)),
            sha=stamp({k: x}),
        )
        for k, x in table.items()
    ]
    save(HOME / "solver.npz", table, act)
    emit("tables", report, act)
    emit("table_check", tests, act)
    emit("table_time_" + act, costs, "export")


if __name__ == "__main__":
    run(sys.argv[1])
