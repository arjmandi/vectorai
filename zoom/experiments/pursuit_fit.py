"""Support and calibration only. No question from the graded panel is used here."""

import csv
import json
import sys
from time import perf_counter as clock

import numpy as np
import torch

from src.data import CACHE, RESULTS, ROOT
from src.matching import TASKS
from src.matching_release import check, verify
from src.pursuit import POLICIES, prepare, support
from src.rays_data import HEADS, VOLUMES, original
from src.tulip import digest, save
from src.velocity_store import check_seals

from .matching_fit import key
from .matching_parity import preset
from .matching_parity import save as publish
from .rays_fit import verify_sources

HOME = CACHE / "pursuit"
SIZE = 256
SEALS = (
    "PURSUIT-PLAN",
    "PURSUIT-CORE",
    "PURSUIT-FIT-PLAN",
    "PURSUIT-FIT",
    "MATCHING-CORE",
    "MATCHING-PLAN",
    "MATCHING-BF",
    "RAYS-INPUTS",
)


def paths(p, b, h, task):
    check(p in POLICIES and b in VOLUMES and 0 <= h < HEADS and task in TASKS)
    return [HOME / f"{p}-{b}-{h:02d}-{task}.{ext}" for ext in ("json", "npz")]


def fingerprint(p):
    return key(
        {
            k: np.frombuffer((ROOT / f"{k}.sha256").read_bytes(), dtype="u1")
            for k in (*SEALS, "PURSUIT-" + p.upper() + "-PARITY")
        }
    )


def read(p, b, h, task):
    meta, path = paths(p, b, h, task)
    info = json.loads(meta.read_bytes())
    check((p, b, h, task) == tuple(info["context"]) and fingerprint(p) == info["pin"])
    check(digest(path) == info["sha"])
    with np.load(path, allow_pickle=False) as z:
        a = dict(z)
    check(key(a) == info["model"])
    check(len(a["chosen"]) == len(np.unique(a["chosen"])) == SIZE)
    return info, a


def fit_record(p, b, h, task, mode):
    meta, path = paths(p, b, h, task)
    if mode == "resume" and meta.is_file():
        return read(p, b, h, task)[0]
    check(mode in ("resume", "repeat", "export", "pilot"))
    if mode == "export":
        check(not meta.exists() and not path.exists())
    start = clock()
    src = original(b, h)
    q = preset(h, task)
    state = prepare(q, src)
    ready = clock()
    ids, beta, detail = support(state, p, SIZE, 330100 + 100 * b + h)
    picked = clock()
    mat = state.exp[:, ids].numpy().copy()
    check(mat.shape == (4096, SIZE) and len(ids) == len(np.unique(ids)) == SIZE)
    data = dict(
        chosen=ids.copy(),
        beta=beta.copy(),
        columns=mat,
        target=state.target.copy(),
        total=state.total.numpy().copy(),
    )
    # Persist only selected addresses and multipliers. Recompute all targets from raw inputs.
    del state
    regenerated = key(data)
    data = {name: data[name] for name in ("chosen", "beta")}
    info = dict(
        pin=fingerprint(p),
        context=[p, b, h, task],
        selection=key({"ids": ids}),
        model=key(data),
        regenerated=regenerated,
        rows=len(q),
        positions=len(src.k),
        size=SIZE,
        **detail,
    )
    print(
        mode,
        p,
        b,
        h,
        task,
        info["scans"],
        detail["under"],
        round(ready - start, 3),
        round(picked - ready, 3),
        info["model"][:16],
        flush=True,
    )
    if mode == "pilot":
        return info
    if mode == "repeat":
        old, earlier = read(p, b, h, task)
        check(
            all(old[k] == v for k, v in info.items())
            and all(np.array_equal(a, earlier[k]) for k, a in data.items())
        )
        return old
    info.update(sha=save(path, data), prepare_s=ready - start, select_s=picked - ready)
    with meta.open("x") as f:
        json.dump(info, f, sort_keys=True)
    return read(p, b, h, task)[0]


def verify_parity(p):
    check_seals("PURSUIT-" + p.upper() + "-PARITY", *SEALS)
    with (RESULTS / f"matching_omp_{p}_parity.csv").open() as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 16)
    check(
        all(int(x["changed"]) == 0 and float(x["held_drift"]) < 1e-5 for x in rows),
        "check released parity",
        p,
    )


def run(p, mode, first=0, last=95):
    check(p in POLICIES)
    verify()
    verify_sources()
    verify_parity(p)
    torch.set_num_threads(1)
    HOME.mkdir(exist_ok=True)
    a, c = int(first), int(last)
    check(0 <= a <= c < 96)
    out = []
    for i in range(a, c + 1):
        book, head, task = VOLUMES[i // 24], (i // 2) % 12, TASKS[i % 2]
        info = fit_record(p, book, head, task, mode)
        if mode == "pilot":
            return
        out.append(
            dict(
                policy=p,
                book=book,
                head=head,
                schedule=task,
                **{k: v for k, v in info.items() if k not in ("pin", "context")},
            )
        )
    if a == 0 and c == 95:
        publish("omp_" + p + "_fit", out, "verify" if mode == "repeat" else "export")


if __name__ == "__main__":
    run(*sys.argv[1:])
