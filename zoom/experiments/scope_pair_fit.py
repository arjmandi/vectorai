"""Repeat the 256-row RAYS writer on both editions with no evaluation prompts."""

import csv
import json
import sys
import time

import numpy as np
import torch

from src.rays import ARMS, VALID, OutputFit, inputs, losses, schedule, teacher
from src.rays_data import calibrate
from src.scope_pair import HOME, OUT, WRITERS, check, emit, encoded, lock, save, sha, stamp
from src.tangent import Memory, average, match
from src.tangent_data import head, path
from src.tangent_learn import encode

LOCKS = (
    "SCOPE-PAIR-PLAN",
    "SCOPE-PAIR-INPUT",
    "SCOPE-PAIR-TEXTS",
    "SCOPE-PAIR-ENCODED",
    "SCOPE-PAIR-FIT-CODE",
    "RAYS-INPUTS",
)


def validation(rows):
    # The seven prespecified 256-row cases of src.rays.select.
    check(
        len(rows) == 110
        and len({r.name for r in rows}) == 110
        and all(r.width == 256 for r in rows)
    )

    def choose(key):
        if key == "field256":
            entries = [r for r in rows if r.field]
        elif key == "direct256":
            entries = [r for r in rows if not r.field]
        elif key == "split256":
            entries = [r for r in rows if r.step == 0 and r.penalty < 0]
        else:
            arm = key.removeprefix("fixed_").removesuffix("256")
            entries = [r for r in rows if r.arm == arm and r.penalty >= 0 and r.step == 512]
        return min(entries, key=lambda r: r.key)

    return {k: choose(k) for k in WRITERS}


def fit(doc, h):
    t0 = time.perf_counter()
    source = Memory(head(doc["k"], h), np.zeros(len(doc["k"]), "f"), head(doc["v"], h))
    q = calibrate(h, True, 4096)
    val = calibrate(h, False, 512)
    start = time.perf_counter()
    mask = schedule(ARMS)
    full = teacher(q, source, mask)
    dev, reference = inputs(val, teacher(val, source, schedule((VALID,))), VALID)
    done = time.perf_counter()
    compact = average(source, 256)
    projected = match(source, compact)
    setup = time.perf_counter()
    candidates = []
    times = {}
    for arm in ARMS:
        b = time.perf_counter()
        x, target = inputs(q, full, arm)
        initial = OutputFit(x, projected, target).fit(0.001)
        if not arm.field:
            candidates.extend(losses(arm, compact, 0, x, target, dev, reference))
        trained = encode(x, target, initial, h, arm.field, checkpoints=(128, 512), batch=128)
        for k, r in trained.items():
            candidates.extend(losses(arm, r, k, x, target, dev, reference))
        times[arm.name] = time.perf_counter() - b
    best = validation(candidates)
    results = {}
    for key, row in best.items():
        mem = row.mem
        check(mem.size == 33280)
        for n in ("k", "b", "v"):
            x = getattr(mem, n)
            check(x.dtype == np.float16)
            results[key + "_" + n] = x
    check(sum(n.nbytes for n in results.values()) == 33280 * len(WRITERS))
    facts = dict(
        source=len(source.b),
        calibration=len(q),
        unique=sum(n for n, d in mask.values()),
        derivatives=sum(d for n, d in mask.values()),
        validation=len(dev),
        candidates=len(candidates),
        records=len(best),
        digest=stamp(results),
        trial_digest=stamp(
            {
                "scores": np.array(
                    [[v.inner, v.strong, v.first_z, v.second_z, v.loss] for v in candidates]
                )
            }
        ),
        best=[dict(rule=k, **row.record()) for k, row in best.items()],
    )
    clocks = dict(
        t0=start - t0,
        teacher=done - start,
        partition=setup - done,
        **times,
        total=time.perf_counter() - t0,
    )
    return results, facts, clocks


def process(part, h, doc, act):
    name = f"fit-{part}-{h:02d}"
    out = HOME / (name + ".npz")
    manifest = HOME / (name + ".json")
    clock = HOME / (name + "-" + act + ".json")
    if clock.exists() and manifest.exists() and out.exists():
        record = json.loads(manifest.read_text())
        timing = json.loads(clock.read_text())
        check(
            record["sha"] == sha(out)
            and record["digest"] == timing["digest"]
            and timing["code"] == sha_source()
        )
        with np.load(out, allow_pickle=False) as f:
            check(record["digest"] == stamp(dict(f)))
    else:
        results, info, clocks = fit(doc, h)
        save(out, results, act)
        requested = dict(part=part, head=h, sha=sha(out), **info)
        timing = dict(part=part, head=h, digest=info["digest"], code=sha_source(), **clocks)
        serial = json.dumps(requested, allow_nan=False, sort_keys=True)
        if act == "export" and not manifest.exists():
            new(manifest, serial)
        check(manifest.read_text() == serial)
        record = json.loads(serial)
        new(clock, json.dumps(timing, allow_nan=False, sort_keys=True))
    print(
        act,
        part,
        h,
        record["candidates"],
        round(timing["total"], 3),
        record["digest"][:12],
        flush=True,
    )
    return record, timing


def sha_source():
    from src.scope_pair import ROOT

    return sha(ROOT / "SCOPE-PAIR-FIT-CODE.sha256")


def new(file, text):
    check(not file.exists())
    tmp = file.with_suffix(".writing")
    tmp.write_text(text)
    tmp.replace(file)


def run(act):
    check(act in ("export", "verify"))
    lock(*LOCKS)
    with (OUT / "rays_inputs.csv").open() as f:
        hashes = {r["name"]: r["sha256"] for r in csv.DictReader(f)}
    for book in ("glass", "wild"):
        p = path(book, "q")
        check(sha(p) == hashes[p.name])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = []
    chosen = []
    work = []
    for part in ("a", "b"):
        doc = encoded(part)
        for h in range(12):
            record, clock = process(part, h, doc, act)
            chosen.extend(dict(part=part, head=h, **row) for row in record.pop("best"))
            data.append(record)
            work.append(clock)
    emit("fits", data, act)
    emit("winners", chosen, act)
    emit("fit_" + act, [dict(sorted(row.items())) for row in work], "export")


if __name__ == "__main__":
    run(*sys.argv[1:])
