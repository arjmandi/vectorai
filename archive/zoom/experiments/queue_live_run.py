"""Serve at full cost. The decision API takes only the document strings and new requests."""

import json
import os
import sys
import tempfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import numpy as np

from experiments.queue_live_parity import prices
from experiments.recovery_fit import restore
from src import gather, gather_model, rescue_model
from src import queue_live as live
from src import squadshifts_device as device
from src.beacon import require
from src.data import CACHE, OUT, RESULTS
from src.fast_quote import Model
from src.queue_budget import ALL, SEED, order
from src.recovery import Recipe
from src.recovery_device import RecoveryReader
from src.velocity_store import check_seals

from .common import write
from .reader_replay import records
from .recovery_live import panel
from .recovery_panels import workload

HOME = CACHE / "queue_timed"
JOBS = ("pilot", "part1", "part2", "part3")


def models(solver):
    shared = device.models()
    q = prices()
    q.update(
        projection=gather.Map(),
        rich=gather_model.Models("field"),
        weak=rescue_model.Models("field"),
        exchange=Model("exchange", solver, mx.float32),
        equilibrium=Model("equilibrium", solver, mx.float32),
    )
    recipe = Recipe(
        **json.loads((OUT / "recovery-live.json").read_bytes())["methods"]["need_direct_protected"][
            "recovery"
        ]
    )
    require(
        recipe.task == "need" and recipe.cap == 320 and recipe.start == "fixed4",
        "Earlier policy changed",
    )
    old = {recipe.task: restore(recipe.task)}
    return shared, q, recipe, old


def select():
    check_seals("FAST-QUOTE-GPU")
    times = records("fast_quote_gpu_impact")
    checks = records("fast_quote_gpu_solves")
    winners = [
        (float(row["median"]), row["method"].split("_")[1])
        for row in times
        if row["method"].startswith("float_")
    ]
    require(
        sorted(name for v, name in winners) == ["host", "metal"]
        and min(v for v, name in winners) > 0
        and {"serial", "metal", "parallel"} == {r["method"] for r in checks}
        and max(float(r["error"]) for r in checks) <= 5e-4,
        "Missing numerical qualification",
    )
    return min(winners)[1]


def key(method, rep):
    require(method in ALL and rep in (1, 2), "Bad attempt")
    return f"{method}-{rep}"


def fingerprint(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def text_fingerprint(strings):
    h = sha256()
    for s in strings:
        row = s.encode("utf-8")
        h.update(len(row).to_bytes(8, "little"))
        h.update(row)
    return h.hexdigest()


def stem(job):
    require(job in JOBS, "Unexpected panel")
    return "queue_timed_" + job


def files(job):
    return tuple(stem(job) + "_" + tag for tag in ("indices", "services", "steps"))


def record(job, slot, method, rep, out, home, common):
    details = out.details
    for name in ("ids", "order", "question"):
        if name == "order" and method == "eight":
            continue
        v = details[name]
        require(
            np.array_equal(common.setdefault(name, v), v),
            "Inconsistent candidate search or ranking",
        )
    p = home / (key(method, rep) + ".npz")
    temp = p.with_suffix(".writing")
    with temp.open("xb") as f:
        np.savez(f, **details)
    os.replace(temp, p)
    receipt = dict(panel=job, slot=slot, method=method, rep=rep)
    r = dict(
        **receipt,
        **out.costs,
        **{
            name + "_sha": fingerprint(details[name])
            for name in ("ids", "order", "response", "trace", "allowed", "code", "question")
        },
        reply_sha=text_fingerprint(v.answer for v in out.replies),
        sha=sha256(p.read_bytes()).hexdigest(),
    )
    steps = [dict(**receipt, **w) for w in out.steps]
    return r, steps


def workload_inputs(job):
    data = panel(job)
    pool = workload(data)
    n = 48 if job == "pilot" else 10_000
    selection = pool[:n]
    warm = [data.queries[j] for j in pool[-16:]]
    live_questions = [data.queries[j] for j in selection]
    require(len(set(live_questions + warm)) == n + 16, "Question reused")
    return data.docs, warm, live_questions, selection


def run(job, solver, docs, warm, questions, home, private):
    t0 = live.now()
    shared, rest, recipe, old = models(solver)
    shared[0].embed(["warm encoder"])
    shared[1].batch([("Which word?", "Just one word.")])
    load = live.now() - t0
    indices = {}
    setup = []
    for category in live.CATEGORIES:
        a, b, r = live.create(private / category, shared, docs, category)
        indices[category] = (a, b)
        setup.append(dict(panel=job, solver=solver, load=load, **r))
        print(job, category, "setup", r["index_bytes"], round(r["setup"], 4), flush=True)
    earlier = RecoveryReader(indices["single"][0], recipe, old, 32)
    timings = {r["category"]: r["setup"] for r in setup}
    k = JOBS.index(job)

    def serve(name, strings):
        if name == "earlier":
            return live.previous(earlier, strings)
        return live.timed(name, *indices[live.category(name)], rest, strings, SEED + k)

    warmup = {}
    for method in ALL:
        demo = serve(method, warm)
        warmup[method] = demo.costs["elapsed"]
        require(demo.costs["n"] == len(warm), "Bad rehearsal")
    print(job, "warm", round(sum(warmup.values()), 4), flush=True)
    common = {}
    attempts = Counter()
    services = []
    steps = []
    prompt_sha = text_fingerprint(questions)
    for slot, method in enumerate(order(job), 1):
        category = live.category(method)
        attempts[method] += 1
        rep = attempts[method]
        mx.reset_peak_memory()
        receipt = serve(method, questions)
        row, w = record(job, slot, method, rep, receipt, home, common)
        row.update(
            category=category,
            warmup=warmup[method],
            setup=timings[category],
            total=timings[category] + row["elapsed"],
            prompt_sha=prompt_sha,
        )
        services.append(row)
        steps.extend(w)
        with (home / "usage.jsonl").open("a") as fp:
            fp.write(json.dumps(dict(row=row, steps=w)) + "\n")
        print(
            job,
            slot,
            method,
            rep,
            row["calls"],
            row["proposals"],
            round(row["elapsed"], 3),
            round(row["total"], 3),
            row["peak"],
            flush=True,
        )
        del receipt
    return setup, services, steps


def main(job, cpu=False):
    require(not cpu or job == "pilot", "CPU is for interface checks only")
    if cpu:
        mx.set_default_device(mx.cpu)
    else:
        require(mx.default_device() == mx.gpu, "Use GPU for measured service")
    check_seals("QUEUE-LIVE-PLAN", "QUEUE-LIVE-BUDGET", "QUEUE-LIVE-PARITY", "QUEUE-LIVE-CODE")
    if job != "pilot":
        check_seals("QUEUE-LIVE-PILOT")
    solver = "host" if cpu else select()
    docs, warm, questions, selection = workload_inputs(job)
    HOME.mkdir(exist_ok=True, parents=True)
    if cpu:
        docs, warm, questions = docs[:64], warm[:3], questions[:9]
    elif job == "pilot":
        docs = docs[:256]
    home = HOME / ("cpu" if cpu else job)
    with tempfile.TemporaryDirectory(prefix="indices-", dir=HOME) as private:
        home.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(prefix="answers-", dir=home) as staging:
            location = Path(staging)
            tables = run(job, solver, docs, warm, questions, location, Path(private))
            np.save(location / "selection.npy", selection[: len(questions)])
            names = files(job)
            for x in location.iterdir():
                os.replace(x, home / x.name)
            for name, rows in zip(names, tables, strict=True):
                if cpu:
                    (home / (name + ".json")).write_text(json.dumps(rows))
                else:
                    write(name, rows)
                    require((RESULTS / (name + ".csv")).is_file(), "Receipt not saved")
    print("verified", job, len(tables[1]), len(tables[2]), flush=True)


if __name__ == "__main__":
    require(
        len(sys.argv) == 2 and sys.argv[1] in (*JOBS, "cpu"),
        "Usage: cpu, pilot or part1 through part3",
    )
    main("pilot" if sys.argv[1] == "cpu" else sys.argv[1], sys.argv[1] == "cpu")
