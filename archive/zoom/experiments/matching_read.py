"""Run all portable records on four books after the complete fitting search is frozen."""

import csv
import hashlib
import json
import sys
from time import perf_counter as clock

import numpy as np
import torch

from src.data import RESULTS, ROOT
from src.edge_data import digest
from src.matching import SELECTORS, SIZES, TASKS, evaluate
from src.matching_read import CONTROLS, PROBES, compare_archive, references, scores
from src.matching_release import WORK, check
from src.rays_data import FOLDER, HEADS, VOLUMES, archive, original, queries, source
from src.rays_data import PROBES as OLD
from src.rays_score import Evaluate
from src.tangent_data import head, load
from src.velocity_store import check_seals

from .matching_fit import key, ready
from .matching_parity import save
from .matching_storage import stored

SEALS = (
    "MATCHING-PLAN",
    "MATCHING-CORE",
    "MATCHING-BF",
    "MATCHING-STORAGE-PLAN",
    "MATCHING-READY",
    "MATCHING-READER",
    "RAYS-READY",
    "RAYS-INPUTS",
    "RAYS-RESULTS",
)


def inputs():
    check_seals(*SEALS)
    with (RESULTS / "rays_inputs.csv").open() as f:
        ids = {r["name"]: r["sha256"] for r in csv.DictReader(f)}
    for b in VOLUMES:
        for path in [source(b), *[archive(b, t) for t in ("k", "v", "queries", "means")]]:
            check(digest(path) == ids[path.name], path)


def records(b, h):
    fit, memory = ready(b, h)
    bf, paper = stored(b, h, fit["stamp"])
    older = load(FOLDER / f"fit-{b}-{h:02d}.npz")
    combined = memory | paper | {name: older[name] for name in CONTROLS}
    check(len(combined) == len(memory) + len(paper) + len(CONTROLS))
    return combined, fit["stamp"], bf["stamp"]


def menu():
    # Report every intended policy, including those with no valid complete reader.
    possible = {
        f"{m}_{t}_{k}_{r}"
        for m in SELECTORS
        for t in SIZES
        for k in TASKS
        for r in ("published", "shift")
    }
    possible.update(
        f"{m}_{t}_{r}" for m in SELECTORS for t in SIZES for r in ("tuned", "first", "second")
    )
    possible.update(
        f"{m}_bf_{k}_{s}{q}"
        for m in SELECTORS
        for k in TASKS
        for s in (("paper", "demo") if m == "rms" else ("paper",))
        for q in ("", "_shift")
    )
    possible.update(CONTROLS)
    check(len(possible) == 43)
    missing = {k: [] for k in sorted(possible)}
    product = hashlib.sha256()
    for tag in SEALS:
        product.update((ROOT / (tag + ".sha256")).read_bytes())
    with (RESULTS / "matching_winner.csv").open() as f:
        chosen = {
            (int(r["book"]), int(r["head"]), r["record"]): r["sha"] for r in csv.DictReader(f)
        }
    with (RESULTS / "matching_storage.csv").open() as f:
        other = {(int(r["book"]), int(r["head"]), r["record"]): r["sha"] for r in csv.DictReader(f)}
    for b in VOLUMES:
        for h in range(HEADS):
            memories, f, p = records(b, h)
            check(set(memories) <= possible)
            product.update((f + p).encode())
            for k in sorted(possible):
                label = (b, h, k)
                check((k in CONTROLS or label in chosen or label in other) == (k in memories))
                if label in chosen:
                    check(chosen[label] == f)
                if label in other:
                    check(other[label] == p)
                if k not in memories:
                    missing[k].append(f"{b}.{h:02d}")
    report = [
        dict(
            record=k,
            complete=int(not a),
            valid_heads=48 - len(a),
            total_heads=48,
            missing=" ".join(a),
            bytes_per_complete_book=399360,
        )
        for k, a in missing.items()
    ]
    active = [k for k, a in missing.items() if not a]
    check(all(k in active for k in CONTROLS))
    check(all(k.endswith(("published", "shift")) and "_256_" in k for k, a in missing.items() if a))
    return report, active, product.hexdigest()


def compute(roster, h, names):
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
        all_models, _, _ = records(b, h)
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


def run_head(roster, h, names, fingerprint, mode):
    path = WORK / f"test_{h:02d}.npz"
    if mode == "verify" or not path.exists():
        check(mode != "verify" or path.exists())
        panel, stats = compute(roster, h, names)
        if not path.exists():
            tmp = path.with_suffix(".pending")
            with tmp.open("wb") as file:
                np.savez_compressed(
                    file, **panel, stamp=fingerprint, meta=json.dumps(stats, allow_nan=False)
                )
            tmp.replace(path)
        with np.load(path, allow_pickle=False) as z:
            check(all(np.array_equal(z[k], v) for k, v in panel.items()))
    with np.load(path, allow_pickle=False) as z:
        check(str(z["stamp"]) == fingerprint)
        stats = json.loads(str(z["meta"]))
        panel = {k: z[k] for k in ("methods", "totals", "mass")}
    check(key(panel) == stats["sha"] and list(panel["methods"]) == names and stats["head"] == h)
    print(
        mode, h, round(stats["total_s"], 2), stats["control_drift"], stats["sha"][:12], flush=True
    )
    return panel, stats


def run(mode):
    torch.set_num_threads(1)
    check(mode in ("pilot", "export", "verify"))
    inputs()
    inventory, names, stamp = menu()
    print(
        "available", len(names), [r["record"] for r in inventory if not r["complete"]], flush=True
    )
    roster = queries()
    costs = []
    result = dict(
        strength=np.array(PROBES),
        methods=np.array(names),
        owner=np.searchsorted(np.array(VOLUMES), roster.owner),
        lengths=np.diff(roster.ptr),
    )
    for h in range(HEADS):
        panel, stats = run_head(roster, h, names, stamp, mode)
        if mode == "pilot":
            return
        costs.append(stats)
        for k in ("totals", "mass"):
            if h == 0:
                result[k] = np.zeros_like(panel[k])
            result[k] += panel[k]
    with np.load(RESULTS / "rays_panels.npz", allow_pickle=False) as z:
        check(all(np.array_equal(result[k], z[k]) for k in ("owner", "lengths")))
        gap = compare_archive(result, z)
    path = RESULTS / "matching_panels.npz"
    if mode == "export" and not path.exists():
        tmp = path.with_suffix(".pending")
        with tmp.open("xb") as file:
            np.savez_compressed(file, **result)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as z:
        check(
            set(result) == set(z.files) and all(np.array_equal(v, z[k]) for k, v in result.items())
        )
    save("read", costs, mode)
    save("inventory", inventory, mode)
    print(
        mode,
        "full",
        sum(r["pairs"] for r in costs),
        "archive",
        gap,
        "result",
        key(result),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1])
