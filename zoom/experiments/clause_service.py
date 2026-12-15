"""Time partial and complete menus, then check every observed score and display."""

import json
import sys
import time

import numpy as np

from experiments.clause_calibrate import DEST, inputs, project
from experiments.clause_grade import lock
from experiments.clause_inference import restore, write
from experiments.clause_lex import combine, vectorizers
from src.clause_bert import Public
from src.clause_data import CACHE, Library, digest, raw, read
from src.clause_exit import buy
from src.clause_serve import (
    MILESTONES,
    ExternalReader,
    LexicalReader,
    SharedReader,
    display,
    extract,
    respond,
)
from src.obligation import transform
from src.show_evidence import many


def calibrate(book, x, s):
    return project(book, x, transform(book, x, s["coefficients"]), s)


def readers(phase):
    menu = {}
    if phase != "initial":
        t = time.perf_counter()
        shared = restore("mean")
        elapsed = time.perf_counter() - t
        exits = json.loads((DEST / "exits.json").read_bytes())
        names = {
            "shared": "full",
            "early": "early",
            "mix_selected": exits["selected"],
            "mix_half": exits["half"],
        }
        used = set()
        for k, r in names.items():
            if r in used:
                continue
            used.add(r)
            menu[k] = (SharedReader(shared, r), r, elapsed)
    if phase != "throughput":
        t = time.perf_counter()
        public = Public()
        menu["external"] = (ExternalReader(public), "public", time.perf_counter() - t)
    t = time.perf_counter()
    linear = LexicalReader(vectorizers, combine)
    menu["lexical"] = (linear, "all", time.perf_counter() - t)
    return menu


def exercise(
    raw_book, raw_docs, ids, name, method, net, policy, setup, spec, direct, repeat, limits
):
    """No archives or annotations accessible in the service path."""
    t = time.perf_counter()
    book = extract(raw_book, ids)
    documents = [raw_docs[i] for i in ids]
    net.prepare(book, documents)
    encoded = time.perf_counter() - t
    use = None
    start = 0
    elapsed = encoded
    neural = cost = plots = emit = 0.0
    total_bytes = total_words = 0
    records = []
    observed = []
    outputs = []
    for stop in limits:
        t = time.perf_counter()
        if use is None or policy == "public":
            x = net.buy(start, stop)
            u = time.perf_counter()
            neural += u - t
            use = calibrate(book, x, spec)
            cost += time.perf_counter() - u
        t1 = time.perf_counter()
        z = display(book, use, method, start, stop)
        t2 = time.perf_counter()
        payload = respond(book, use, z, start)
        t3 = time.perf_counter()
        plots += t2 - t1
        emit += t3 - t2
        elapsed += t3 - t
        total_bytes += len(payload)
        total_words += int((z * book.words[None, :, None]).sum())
        w = net.work
        records.append(
            dict(
                trial=repeat,
                model=name,
                policy=policy,
                doc=int(ids[0]) if len(ids) == 1 else -1,
                documents=len(book),
                topic=stop,
                answers=stop * len(book),
                setup_s=setup,
                encode_s=encoded,
                infer_s=neural,
                calibrate_s=cost,
                show_s=plots,
                emit_s=emit,
                elapsed=elapsed,
                increment=t3 - t + (encoded if not start else 0),
                bytes=total_bytes,
                words=total_words,
                windows=w.windows,
                tokens=w.tokens,
                padded=w.padded,
                layer_tokens=w.layer_tokens,
                padded_layer=w.padded_layer,
                start_width=w.early,
                end_width=w.late,
                batches=w.batches,
                cache_peak=w.cache_peak,
            )
        )
        observed.append(use)
        outputs.append(z)
        start = stop
    rest = time.perf_counter()
    matches = []
    for rule in dict.fromkeys([direct, "chain_reverse"]):
        tic = time.perf_counter()
        full = display(book, use, rule, 0, 17)
        t1 = time.perf_counter()
        size = len(respond(book, use, full, 0))
        matches.append(
            dict(rule=rule, show_s=t1 - tic, emit_s=time.perf_counter() - t1, bytes=size)
        )
    return records, observed, outputs, matches, net.work.selects, time.perf_counter() - rest


def reference(book, name, spec):
    source = inputs(book, name)
    expected = calibrate(book, source, spec)
    mask = many(book, expected, "chain_reverse", "word")
    return expected, mask


def check(book, ids, observed, outputs, ref, mask, limits):
    coords = np.concatenate([np.arange(book.ptr[i], book.ptr[i + 1]) for i in ids])
    start = 0
    differences = []
    for stop, current, state in zip(limits, observed, outputs, strict=True):
        pos = slice(start, stop)
        changes = np.not_equal(current["guess"][:, pos], ref["guess"][ids, pos])
        xorn = state != mask[:, coords, pos]
        differences.append(
            dict(
                score_max=float(np.abs(current["raw"][:, pos] - ref["raw"][coords, pos]).max()),
                prob_max=float(np.abs(current["prob"][:, pos] - ref["prob"][coords, pos]).max()),
                judge_changes=int(changes.sum()),
                span_changes=int(xorn.sum()),
                level_changes=int(xorn.any(1).sum()),
            )
        )
        start = stop
    return differences


def exits(book, ids, policy, current):
    if policy in ("all", "early", "public", "full"):
        return 0
    lib = Library(extract(book, ids))
    coords = np.concatenate([np.arange(book.ptr[i], book.ptr[i + 1]) for i in ids])
    early = np.load(CACHE / f"shared-{book.name}-mean-normal.npy", mmap_mode="r")[0, coords]
    expected = buy([x[0] for x in lib.options], early, policy)
    return len(set(current).symmetric_difference(x.spans[0] for x in expected))


def run(phase):
    import torch

    if phase not in ("initial", "pilot", "throughput", "test"):
        raise ValueError(phase)
    torch.set_num_threads(2)
    if phase != "initial":
        lock("check")
    stage = "dev" if phase in ("initial", "pilot") else "test"
    book = read(stage)
    raw_docs = [{k: d[k] for k in ("text", "spans")} for d in raw(stage)["documents"]]
    jobs = readers(phase)
    keys = list(jobs)
    order = sorted(range(len(book)), key=lambda i: digest(book.text[i]))
    if phase == "throughput":
        grouping = [list(range(len(book)))]
        turns = (17,)
    else:
        n = {"initial": 1, "pilot": 2, "test": 12}[phase]
        grouping = [[d] for d in order[:n]]
        turns = MILESTONES
    specs = {}
    for k in keys:
        specs[k] = json.loads((DEST / f"{k}.json").read_bytes())
    if "external" in keys and specs["external"]["calibration"] != "scale":
        raise ValueError("Selected evidence calibration may use unseen topics")
    decisions = {
        k: json.loads((DEST / f"{k}-views.json").read_bytes())["word"]["direct"] for k in keys
    }
    reps = 2 if phase == "test" else 1
    # Touch the local native solvers on artificial data before measuring a service.
    from src.claim_mask import Requirements, gap_best
    from src.show_evidence import add_best

    dummy = Requirements([0.03], [0.1], [12])
    dummy.best([48])
    gap_best(dummy.p, dummy.q, dummy.cost, [48])
    add_best(dummy.p, dummy.cost, [48])
    reports = []
    prices = []
    audited = {}
    for rep in range(reps):
        jobs_in_order = list(enumerate(grouping))
        if rep:
            jobs_in_order.reverse()
        for step, ids in jobs_in_order:
            names = keys[step % len(keys) :] + keys[: step % len(keys)]
            if rep:
                names = names[::-1]
            for k in names:
                records, observed, answers, matched, opened, _ = exercise(
                    book,
                    raw_docs,
                    ids,
                    k,
                    "chain_reverse",
                    *jobs[k],
                    specs[k],
                    decisions[k],
                    rep,
                    turns,
                )
                if k not in audited:
                    audited[k] = reference(book, k, specs[k])
                diff = check(book, ids, observed, answers, *audited[k], turns)
                missed = exits(book, ids, jobs[k][1], opened)
                for x, y in zip(records, diff, strict=True):
                    x.update(y)
                    x["exits_changed"] = missed
                reports.extend(records)
                prices.extend(
                    dict(trial=rep, doc=records[-1]["doc"], model=k, **v) for v in matched
                )
                print(
                    phase,
                    rep,
                    step,
                    k,
                    round(records[-1]["elapsed"], 4),
                    sum(x["judge_changes"] for x in records),
                    sum(x["span_changes"] for x in records),
                    max(x["score_max"] for x in records),
                    missed,
                    flush=True,
                )
                write("clause_service_" + phase, reports)
                write("clause_service_" + phase + "_displays", prices)
    if phase in ("initial", "pilot"):
        assert not any(
            v["judge_changes"] or v["score_max"] > 5e-4 or v["exits_changed"] for v in reports
        )


if __name__ == "__main__":
    run(sys.argv[1])
