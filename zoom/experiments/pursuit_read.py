"""Read the independent pursuit fits using the same teacher checks as MATCHING."""

import sys
from time import perf_counter as clock

import numpy as np
import torch

from src.data import RESULTS
from src.matching import TASKS, evaluate
from src.matching_read import CONTROLS, PROBES, compare_archive, references, scores
from src.matching_release import check
from src.pursuit import POLICIES
from src.rays_data import FOLDER, HEADS, VOLUMES, original, queries
from src.rays_data import PROBES as OLD
from src.rays_score import Evaluate
from src.tangent_data import head, load
from src.tulip import digest
from src.velocity_store import check_seals

from .matching_fit import key
from .matching_grade import rows
from .matching_parity import save
from .matching_read import inputs
from .pursuit_fit import verify_parity
from .pursuit_refit import label, path, writers


def intended(p):
    forms = ["bf_" + schedule + "_" + tag for schedule in TASKS for tag in ("paper", "shift")]
    forms.extend(("fp_tuned", "fp_first", "fp_second"))
    return {label(p, name) for name in forms}


def assemble(b, h, catalog):
    mem = {}
    for p, records in catalog.items():
        data = path(p, b, h)
        check(digest(data) == records[b, h][0])
        with np.load(data, allow_pickle=False) as z:
            extra = writers(dict(z))
        check(set(extra) == records[b, h][1] and not set(extra) & set(mem))
        mem.update(extra)
    older = load(FOLDER / f"fit-{b}-{h:02d}.npz")
    for name in CONTROLS:
        mem[name] = older[name]
    return mem


def inventory(policies):
    check(tuple(policies) in (("fast",), tuple(POLICIES)))
    catalog = {}
    missing = {}
    for p in policies:
        verify_parity(p)
        check_seals("PURSUIT-" + p.upper() + "-FIT", "PURSUIT-" + p.upper() + "-READY")
        possibilities = intended(p)
        records = {}
        for row in rows("matching_omp_" + p + "_records"):
            loc = (int(row["book"]), int(row["head"]))
            digest, names = records.setdefault(loc, (row["sha"], set()))
            name = row["record"]
            check(
                row["policy"] == p
                and digest == row["sha"]
                and name in possibilities
                and name not in names
            )
            names.add(name)
        check(set(records) == {(b, h) for b in VOLUMES for h in range(HEADS)})
        for name in possibilities:
            missing[name] = [
                f"{b}.{h:02d}"
                for (b, h), (_, available) in sorted(records.items())
                if name not in available
            ]
        catalog[p] = records
    table = [
        dict(
            record=name,
            complete=int(not bad),
            valid_heads=48 - len(bad),
            total_heads=48,
            missing=" ".join(bad),
            bytes_per_complete_book=399360,
        )
        for name, bad in sorted(missing.items())
    ]
    good = [r["record"] for r in table if r["complete"]]
    check(good and all("_bf_" in k for k, v in missing.items() if v))
    return catalog, table, [*CONTROLS, *good]


def compute(roster, h, names, catalog):
    start = clock()
    q = head(roster.q, h).astype("d")
    chosen = np.unique(np.linspace(0, len(q) - 1, 7, dtype=int))
    ref = []
    engines = []
    lengths = []
    drift = 0.0
    seconds = 0.0
    reader = 0.0
    for b in VOLUMES:
        begin = clock()
        model = original(b, h)
        lengths.append(len(model.k))
        value = references(q, model)
        seconds += clock() - begin
        for t, y in zip(PROBES, value, strict=True):
            oracle = evaluate(t * q[chosen], model)
            drift = max(
                drift,
                float(np.max(abs(y.y[chosen] - oracle.y))),
                float(np.max(abs(y.z[chosen] - oracle.z))),
            )
        check(drift < 1e-10, drift)
        ref.append(value)
        del model
        begin = clock()
        all_models = assemble(b, h, catalog)
        engines.append(Evaluate({k: all_models[k] for k in names}))
        reader += clock() - begin
        print("reference", h, b, round(seconds, 2), flush=True)
    check(sum(lengths) == 537196 and len(q) == 10912)
    start_read = clock()
    totals, mass = scores(q, roster.ptr, ref, engines, lengths)
    completed = clock()
    panel = dict(methods=np.array(names), totals=totals, mass=mass)
    with np.load(FOLDER / f"test-{h:02d}.npz", allow_pickle=False) as z:
        old = dict(methods=z["methods"], strength=OLD, totals=z["observations"], mass=z["mass"])
    gap = compare_archive(panel, old)
    cost = dict(
        head=h,
        tokens=len(q),
        positions=sum(lengths),
        strengths=2,
        profiles=len(names),
        pairs=len(q) * sum(lengths) * 2,
        drift=drift,
        control_drift=gap,
        reference_s=seconds,
        load_s=reader,
        joint_estimate_and_score_s=completed - start_read,
        total_s=completed - start,
        sha=key(panel),
    )
    return panel, cost


def run(mode, *policies):
    torch.set_num_threads(1)
    check(mode in ("export", "verify", "pilot"))
    inputs()
    check_seals("PURSUIT-VALUE", "PURSUIT-READ", "MATCHING-READ")
    if mode == "verify":
        check_seals("PURSUIT-SCORED")
    catalog, table, names = inventory(policies)
    print("reading", mode, policies, len(names), flush=True)
    roster = queries()
    result = dict(
        strength=np.array(PROBES),
        methods=np.array(names),
        owner=np.searchsorted(np.array(VOLUMES), roster.owner),
        lengths=np.diff(roster.ptr),
    )
    costs = []
    for h in range(HEADS):
        panel, stat = compute(roster, h, names, catalog)
        costs.append(stat)
        print(h, stat["control_drift"], round(stat["total_s"], 3), flush=True)
        if mode == "pilot":
            return
        for k in ("totals", "mass"):
            if h == 0:
                result[k] = np.zeros_like(panel[k])
            result[k] += panel[k]
    for source in ("rays", "matching"):
        with np.load(RESULTS / (source + "_panels.npz"), allow_pickle=False) as z:
            check(all(np.array_equal(result[k], z[k]) for k in ("owner", "lengths")))
            print("drift", source, compare_archive(result, z), flush=True)
    dest = RESULTS / "matching_omp_panels.npz"
    if mode == "export" and not dest.exists():
        tmp = dest.with_suffix(".pending")
        with tmp.open("xb") as file:
            np.savez_compressed(file, **result)
        tmp.replace(dest)
    with np.load(dest, allow_pickle=False) as z:
        check(
            set(z.files) == set(result) and all(np.array_equal(x, z[k]) for k, x in result.items())
        )
    if mode == "verify":
        earlier = rows("matching_omp_read_export")
        for r, q in zip(earlier, costs, strict=True):
            check(r["sha"] == q["sha"] and int(r["head"]) == q["head"])
    save("omp_inventory", table, mode)
    save("omp_read_" + mode, costs, "export")
    print("done", mode, key(result), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
