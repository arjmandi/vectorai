"""Run standalone services in rotated order, then compare the paired requests."""

import csv
import subprocess
import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.edge_data import digest
from src.enumeration import fingerprint, records

CONFIG = ("paper", "card")
ROLES = ("dense", "direct", "factor")
STAGES = ("tokenize", "encoder", "head", "decode", "total", "menu_build", "menu_zoom", "rescore")
WORKER = """
from time import perf_counter
import sys
from experiments.diagonal_clock import serve
print("STARTUP", perf_counter() - float(sys.argv[1]), flush=True)
serve(*sys.argv[2:5],int(sys.argv[5]))
"""


def run(phase):
    from .common import write

    if phase not in ("pilot", "valid"):
        raise ValueError("pilot or valid")
    if phase == "valid":
        subprocess.run([sys.executable, "-m", "experiments.diagonal_clock", "verify"], check=True)
    records = []
    for rep in range(1 if phase == "pilot" else 3):
        for config in CONFIG if rep % 2 == 0 else CONFIG[::-1]:
            for rank, role in enumerate(ROLES[rep:] + ROLES[:rep]):
                ready = clock()
                args = [sys.executable, "-c", WORKER, str(ready), phase, config, role, str(rep)]
                child = subprocess.run(args, text=True, capture_output=True)
                if child.returncode:
                    print(child.stdout, child.stderr, flush=True)
                    child.check_returncode()
                wall = clock() - ready
                launch = [s for s in child.stdout.splitlines() if s.startswith("STARTUP ")]
                if len(launch) != 1:
                    raise RuntimeError("Missing import clock")
                startup = float(launch[0].split()[1])
                p = RESULTS / f"diagonal_{phase}_{config}_{role}_{rep}.csv"
                records.append(
                    dict(
                        config=config,
                        role=role,
                        rep=rep,
                        rank=rank,
                        startup=startup,
                        wall=wall,
                        file=p.name,
                        sha256=digest(p),
                    )
                )
                print(child.stdout.splitlines()[-1], "wall", wall, flush=True)
                write(f"diagonal_{phase}_process", records)
    summarize(phase)


def blocks(a, b, groups, setup_a=0.0, setup_b=0.0, samples=10000, seed=1937):
    """Ratios of service totals. Each source sampled as a unit. Setup is charged once."""
    if len(a) != len(b) or len(a) != len(groups) or not len(a) or samples < 1:
        raise ValueError("Incompatible costs")
    idx = np.unique(groups, return_inverse=True)[1]
    aa = np.bincount(idx, weights=a)
    bb = np.bincount(idx, weights=b)
    gen = np.random.default_rng(seed)
    values = np.empty(samples)
    for k in range(0, samples, 500):
        n = min(500, samples - k)
        sel = gen.integers(len(aa), size=(n, len(aa)))
        values[k : k + n] = (aa[sel].sum(1) + setup_a) / (bb[sel].sum(1) + setup_b)
    lo, hi = np.quantile(values, [0.0125, 0.9875])
    return (aa.sum() + setup_a) / (bb.sum() + setup_b), lo, hi, len(aa)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(phase):
    from .common import write
    from .diagonal_clock import REPS, N, label, order, pick_cases
    from .diagonal_modes import frozen
    from .diagonal_pilot import pick
    from .diagonal_validate import methods

    if phase == "pilot":
        data = [r.x for r in records("train", labeled=False) if not r.x.held][:128]
        n, reps = 4, 1
        modes = {cfg: {"direct": "thin_window", "factor": "thin_factor"} for cfg in CONFIG}
        ids = [[k for k, _ in pick("pilot", None)]]
    else:
        data = [r.x for r in records("valid", labeled=False)]
        n, reps = N, REPS
        modes = frozen()
        ids = [pick_cases(data, i) for i in range(reps)]
    groups = [fingerprint(data[i].words) for i in sorted(ids[0])]
    bank = {}
    detail = {}
    summary = []
    for row in read(RESULTS / f"diagonal_{phase}_process.csv"):
        key, role, rep = row["config"], row["role"], int(row["rep"])
        if role != order(rep)[int(row["rank"])]:
            raise ValueError("Different execution order")
        job = label(phase, key, role, rep)
        path = RESULTS / (job + ".csv")
        if row["file"] != path.name or digest(path) != row["sha256"]:
            raise OSError("Unverified clock file")
        lines = read(path)
        if [int(z["case"]) for z in lines] != ids[rep]:
            raise ValueError("Unexpected workload")
        method = methods(key, modes)[role]
        for j, z in enumerate(lines):
            if (z["role"], z["config"], int(z["rep"]), int(z["position"]), z["method"]) != (
                role,
                key,
                rep,
                j,
                method,
            ):
                raise ValueError("Unexpected execution")
        seq = sorted(lines, key=lambda a: int(a["case"]))
        key3 = key, role, rep
        if key3 in bank:
            raise ValueError("Duplicate run")
        detail[key3] = seq
        bill = {s: sum(float(z[s]) for z in seq) for s in STAGES}
        setup, startup = float(seq[0]["setup"]), float(row["startup"])
        if abs(sum(bill[k] for k in STAGES[:4]) - bill["total"]) > 1e-7:
            raise ArithmeticError("Uncharged work")
        entry = dict(
            config=key,
            role=role,
            method=method,
            rep=rep,
            n=n,
            rss=int(seq[0]["rss"]),
            startup=startup,
            setup=setup,
            **bill,
            service=setup + bill["total"],
            cold=startup + setup + bill["total"],
            tokens=sum(int(z["tokens"]) for z in seq),
            clipped=sum(int(z["clipped"]) for z in seq),
            bytes=sum(int(z["length"]) for z in seq),
            zooms=17 * n,
            zoom_bytes=sum(int(z["zoom_bytes"]) for z in seq),
            zoom_ratio=bill["rescore"] / (bill["menu_build"] + bill["menu_zoom"]),
        )
        summary.append(entry)
        bank[key3] = entry

    def totals(key, role, metric):
        return np.array([bank[key, role, r][metric] for r in range(reps)])

    def by_question(key, role, metric):
        return np.mean(
            [[float(z[metric]) for z in detail[key, role, r]] for r in range(reps)], axis=0
        )

    def changed(key, role, which):
        other = {(j, z[which]) for j, z in enumerate(detail[key, "dense", 0])}
        return sum(
            int((i, z[which]) not in other)
            for r in range(reps)
            for i, z in enumerate(detail[key, role, r])
        )

    comparison = []
    for key in CONFIG:
        for role in ROLES[:2]:
            a = by_question(key, role, "total")
            b = by_question(key, "factor", "total")
            setup_a, setup_b = (totals(key, name, "setup").mean() for name in (role, "factor"))
            ratio, lo, hi, m = blocks(a, b, groups, setup_a, setup_b)
            ratios = {
                stage: totals(key, role, stage).mean() / totals(key, "factor", stage).mean()
                for stage in ("cold", "total", "encoder", "head", "decode")
            }
            individual = totals(key, role, "service") / totals(key, "factor", "service")
            row = dict(
                config=key,
                other=role,
                n=n,
                groups=m,
                repeats=reps,
                contender=modes[key]["factor"],
                control=methods(key, modes)[role],
                main=b.sum() + setup_b,
                reference=a.sum() + setup_a,
                ratio=ratio,
                low=lo,
                high=hi,
                minimum=individual.min(),
                maximum=individual.max(),
                **ratios,
                main_changed=changed(key, "factor", "sha256"),
                control_changed=changed(key, role, "sha256"),
                main_zoom=changed(key, "factor", "zoom_sha256"),
                control_zoom=changed(key, role, "zoom_sha256"),
            )
            comparison.append(row)
            print(row, flush=True)
    write(f"diagonal_{phase}_services", summary)
    write(f"diagonal_{phase}_times", comparison)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "summarize":
        summarize(sys.argv[1])
    else:
        run(sys.argv[1])
