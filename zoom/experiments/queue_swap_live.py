"""Fresh service only. One complete collection per process and repetition."""

import json
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

from src.queue_live import CATEGORIES, create, now
from src.queue_swap import (
    ARMS,
    CACHE,
    ORIGINAL,
    PANELS,
    REPS,
    check,
    emit,
    order,
    pins,
    recipe,
    sha,
)
from src.queue_swap_live import Assets, serve
from src.recovery_device import RecoveryReader

from . import queue_live_run as old

SEALS = ("QUEUE-SWAP-PLAN", "QUEUE-SWAP-CODE", "QUEUE-SWAP-PARITY", "QUEUE-SWAP-SERVICE")
REPORTS = ("indices", "services", "waves")


def folder(panel, rep):
    check(panel in ("pilot", *PANELS) and rep in REPS)
    return CACHE / (panel + "_" + str(rep))


def write_new(p, obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False, default=lambda v: v.item()) + "\n"
    buf = p.with_suffix(".pending")
    check(not p.exists(), p)
    buf.write_text(data)
    buf.replace(p)


def record(out, who, root, common):
    details = out.details
    for key in ("ids", "question", "order"):
        if key == "order" and recipe(who).service == "eight":
            continue
        check(np.array_equal(common.setdefault(key, details[key]), details[key]), key, who)
    dest = root / (who + ".npz")
    check(not dest.exists())
    tmp = dest.with_suffix(".pending")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **details)
    tmp.replace(dest)
    return dict(
        **{
            k + "_sha": old.fingerprint(details[k])
            for k in ("ids", "question", "order", "response", "trace", "allowed", "code")
        },
        reply_sha=old.text_fingerprint(a.answer for a in out.replies),
        sha=sha(dest),
    )


def live(job, rep, docs, warm, questions, home, private):
    solver = old.select()
    check(solver == "metal" and mx.default_device() == mx.gpu and tuple(old.ALL) == ORIGINAL)
    start = now()
    shared, rest, rule, models = old.models(solver)
    extra = Assets.load(solver)
    shared[0].embed(["warm encoder"])
    shared[1].batch([("Which word?", "Just one word.")])
    load = now() - start
    indices = {}
    setups = []
    for category in CATEGORIES:
        t = now()
        reader, aux, info = create(private / category, shared, docs, category)
        elapsed = now() - t
        indices[category] = (reader, aux)
        check(elapsed >= info["setup"] > 0)
        setups.append(
            dict(panel=job, rep=rep, solver=solver, load=load, outer_setup=elapsed, **info)
        )
        print("created", job, rep, category, round(elapsed, 4), flush=True)
    costs = {s["category"]: s["outer_setup"] for s in setups}
    earlier = RecoveryReader(indices["single"][0], rule, models, 32)
    rehearsal = {}
    for name in ARMS:
        t = now()
        item, _, _ = serve(name, job, indices, rest, earlier, extra, warm)
        rehearsal[name] = now() - t
        check(item.costs["n"] == len(warm) == 16)
    print("warm", len(warm), round(sum(rehearsal.values()), 3), flush=True)
    common = {}
    stamp = old.text_fingerprint(questions)
    services, steps = [], []
    for slot, name in enumerate(order(job, rep), 1):
        category = recipe(name).category
        mx.reset_peak_memory()
        t = now()
        output, changed, modified = serve(name, job, indices, rest, earlier, extra, questions)
        elapsed = now() - t
        check(elapsed >= output.costs["elapsed"] > 0 and output.costs["n"] == len(questions))
        signature = record(output, name, home, common)
        tag = dict(panel=job, rep=rep, slot=slot, method=name)
        row = dict(
            **tag,
            category=category,
            setup=costs[category],
            outer=elapsed,
            total=costs[category] + elapsed,
            warmup=rehearsal[name],
            spatial_queries=changed,
            passage_solves_replaced=modified,
            prompt_sha=stamp,
            **output.costs,
            **signature,
        )
        services.append(row)
        steps.extend(dict(**tag, **w) for w in output.steps)
        print(
            job, rep, slot, name, row["calls"], row["proposals"], round(row["total"], 3), flush=True
        )
    write_new(home / "output.json", dict(indices=setups, services=services, waves=steps))


def launch(job, rep):
    check(job in ("pilot", *PANELS) and rep in REPS)
    if job != "pilot":
        pins(*SEALS, "QUEUE-SWAP-GRADE", "QUEUE-SWAP-PILOT")
    home = folder(job, rep)
    check(not home.exists(), "A fresh location is required", home)
    docs, warm, questions, _ = old.workload_inputs(job)
    check(len(questions) == (48 if job == "pilot" else 10_000))
    home.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as private:
        live(job, rep, docs, warm, questions, home, Path(private))


def merge(mode):
    pins(*SEALS, "QUEUE-SWAP-GRADE", "QUEUE-SWAP-PILOT")
    all_data = []
    for job in PANELS:
        for rep in REPS:
            home = folder(job, rep)
            d = json.loads((home / "output.json").read_bytes())
            check(set(d) == set(REPORTS))
            check(len(d["indices"]) == 3 and len(d["services"]) == len(ARMS))
            check(tuple(r["method"] for r in d["services"]) == order(job, rep))
            for r in d["services"]:
                check(r["panel"] == job and r["rep"] == rep and r["n"] == 10000)
                check(r["sha"] == sha(home / (r["method"] + ".npz")))
            all_data.append(d)
    for k in REPORTS:
        v = [x for d in all_data for x in d[k]]
        emit(k, v, mode)
        print(k, mode, len(v))


if __name__ == "__main__":
    action, arg = sys.argv[1:]
    if action == "merge":
        merge(arg)
    else:
        launch(action, int(arg))
