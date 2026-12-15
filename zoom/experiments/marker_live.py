"""Measured deployments from raw text. There is no ability to consult replayed marker results."""

import json
import os
import resource
import sys
import time

import numpy as np

from src.clause_bert import Public, prepare
from src.clause_data import read
from src.clause_serve import extract
from src.clean_serve import additive, packed, payload, small
from src.marker_service import execute, located, recover, select
from src.opinion_buy import order

from .clean_live import clocks
from .laya_fetch import prepare as artifact
from .marker_fit import MODEL, SPEC, stored
from .marker_inputs import AREA, book_inputs

JOBS = (
    "one_new",
    "primary_32",
    "primary_16",
    "primary_8",
    "constant_8",
    "statement_8",
    "all",
    "laya",
    "batch17",
)


def first(book, docs, pool, more):
    raw = {}
    work = dict(passes=0, groups=len(book), windows=0, input_tokens=0)
    for k in ("shared", "lexical"):
        reader = pool["models"][k]
        reader.prepare(book, docs)
        raw[k] = reader.buy(0, 17)
        bill = reader.work
        work["input_tokens"] += bill.tokens
        work["passes"] += bill.windows
        work["windows"] += bill.windows
    applied = {k: pool["calibrate"](book, x, pool["specs"][k]) for k, x in raw.items()}
    y, t = small(book, raw, applied, "one_new", pool["first"], pool["shape"]["one"]["new"])
    prep = dict(one_new=y)
    if more:
        prep["one_direct"] = small(
            book, raw, applied, "one_direct", pool["first"], pool["shape"]["one"]["direct"]
        )[0]
        prep["first"] = small(book, raw, applied, "first", pool["first"], None)[0]
        for k in applied:
            prep[k] = applied[k]["prob"]
    return prep, t, work


def run_one(book, docs, pool, name):
    start = time.perf_counter()
    reads = shown = np.zeros(0, bool)
    setup = ["spec", "shared", "lexical"]
    calls = tokens = 0
    prepare_s = allocate_s = expert_s = update_s = 0.0
    if name in ("laya", "batch17"):
        p, t, work = packed(pool["models"]["public"], book, docs, 4 if name == "laya" else 17)
        rule = name
        setup = ["laya"]
        tau = 0.88
        initial = time.perf_counter() - start
    else:
        more = name != "one_new"
        prep, t, work = first(book, docs, pool, more)
        p = prep["one_new"]
        tau = pool["threshold"]["one_new"]
        t0 = time.perf_counter()
        initial = t0 - start
        if more:
            setup.extend(["specialist", "markers"])
            model = pool["channel"]
            spec = pool["markers"]
            rule, divisor = name.split("_") if name != "all" else ("all", 1)
            windows = prepare(docs, book.keys, book.claims)
            prep.update(located(book, windows))
            t1 = time.perf_counter()
            x, forecast, reads, shown = select(book, prep, model, spec, rule, int(divisor))
            t2 = time.perf_counter()
            signal, calls, tokens = execute(book, windows, prep, reads, shown, pool["specialist"])
            t3 = time.perf_counter()
            p = recover(x, forecast, model, spec, shown, signal).reshape(t.shape)
            tau = spec["thresholds"][rule]
            t4 = time.perf_counter()
            prepare_s = t1 - t0
            allocate_s = t2 - t1
            expert_s = t3 - t2
            update_s = t4 - t3
    linked = additive(book, p)
    t5 = time.perf_counter()
    response = payload(book, p, t, tau, linked)
    end = time.perf_counter()
    row = dict(
        method=name,
        n=len(book),
        statements=len(book) * len(book.keys),
        first=initial,
        prepare=prepare_s,
        allocate=allocate_s,
        expert=expert_s,
        update=update_s,
        view=t5 - start - initial - prepare_s - allocate_s - expert_s - update_s,
        emit=end - t5,
        seconds=end - start,
        bytes=len(response),
        threshold=tau,
        specialty=calls,
        specialty_tokens=tokens,
        specialty_padded=calls * 512,
        released=int(shown.sum()),
        all_input=work["input_tokens"] + tokens,
        **work,
    )
    return dict(p=p, t=t.astype(np.int8), view=linked, orders=reads, shown=shown), setup, row


def run(stage, restart=False):
    if stage not in ("pilot", "test"):
        raise ValueError("Unexpected panel")
    t = time.perf_counter()
    frozen = artifact()
    elapsed = time.perf_counter() - t
    pool, s = clocks(frozen)
    s["artifacts"] = elapsed
    t = time.perf_counter()
    pool["specialist"] = Public()
    s["specialist"] = time.perf_counter() - t
    t = time.perf_counter()
    pool["channel"] = stored(MODEL)
    pool["markers"] = json.loads(SPEC.read_bytes())
    s["markers"] = time.perf_counter() - t
    root = AREA / ("live-" + stage)
    root.mkdir(exist_ok=True, parents=True)
    (root / ("setup_restart.json" if restart else "setup.json")).write_text(
        json.dumps(s, indent=2) + "\n"
    )
    print("prepared", s, flush=True)
    book = read("test" if stage == "test" else "dev")
    docs = book_inputs(book)
    groups = order(book.text)
    if stage == "pilot":
        groups = [groups[0][:1]]
    g = np.random.default_rng(7753)
    for j, ids in enumerate(groups):
        jobs = g.permutation(JOBS)
        file = root / f"group_{j}.npz"
        if restart and file.exists():
            with np.load(file) as h:
                if not np.array_equal(h["jobs"], jobs) or not np.array_equal(h["ids"], ids):
                    raise ValueError("Older trial has different ordering")
            continue
        part = extract(book, ids)
        texts = [docs[k] for k in ids]
        traces = dict(jobs=jobs, ids=ids)
        rows = []
        for i, k in enumerate(jobs):
            out, setup, row = run_one(part, texts, pool, str(k))
            if not np.isfinite(out["p"]).all():
                raise ArithmeticError("Invalid answer")
            for key, x in out.items():
                traces[k + "_" + key] = x
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rows.append(dict(group=j, number=i, cold=sum(s[z] for z in setup), peak=peak, **row))
            print(
                stage,
                j,
                i,
                k,
                row["specialty"],
                row["all_input"],
                round(row["seconds"], 4),
                peak,
                flush=True,
            )
        traces["invoice"] = np.asarray(json.dumps(rows, allow_nan=False))
        with open(root / "current.part", "wb") as stream:
            np.savez_compressed(stream, **traces)
        os.replace(root / "current.part", file)
    print("finish", stage, len(groups), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], "resume" in sys.argv)
