"""Five freshly built book memories and thirty independent services."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.defer import fixed
from src.defer_service import QueryEngine, lazy
from src.guten import Shelf, check
from src.guten_service import Index
from src.guten_terms import Dictionary
from src.pool import WRITERS
from src.pool_service import MODES, ONE, build, contextual
from src.punct import Packed
from src.sparse_budget import INDEX
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .defer_live import components, orders
from .guten_data import catalog, inputs
from .guten_reveal import join
from .pool_data import HOME, fetch
from .pool_fit import models
from .pool_select import choices, rank
from .reader_replay import records
from .veto_views import arrays, save

TABLE = "pool_live_"
FINAL = OUT / "pool-live.npz"
TRANSFER = "second_1_8_5"
ALL = "dense.fixed32"
PRIOR = "dense." + TRANSFER


def board(options, primary, rows):
    agenda = [("dense", p) for p in (INDEX[TRANSFER], *map(fixed, (3, 4, 5, 6, 32)))]
    for mode in ONE:
        initial = [
            r for r in rows if r["mode"] == mode and r["selected"] and r["family"] != "fixed"
        ]
        adaptive = [x["method"] for x in sorted(initial, key=rank)]
        check(len(adaptive) == 3 and set(adaptive) == set(options[mode][1:]))
        control = [options[mode][0], *[fixed(i).name for i in (3, 4, 5, 6, 2)]]
        methods = list(dict.fromkeys(control))[:4] + list(dict.fromkeys([TRANSFER, *adaptive]))[:2]
        agenda.extend((mode, INDEX[k]) for k in methods)
    schedule = {k + "." + p.name: (k, p) for k, p in agenda}
    chosen = ".".join(primary)
    check(len(schedule) == 30 and ALL in schedule and PRIOR in schedule and chosen in schedule)
    return schedule, chosen


def schedule():
    options, primary = choices()
    rows = []
    for r in records("pool_validation"):
        rows.append({k: v if k in ("method", "mode", "family") else float(v) for k, v in r.items()})
    return board(options, primary, rows)


def rotation(i):
    cut = i % len(MODES)
    return MODES[cut:] + MODES[:cut]


def read_book(m, engines, number):
    t = clock()
    book = inputs(m)
    parsed = clock()
    shelf = Shelf.build(book.chunks)
    library = (Packed.build(shelf), Dictionary.build(shelf))
    elapsed = clock() - parsed
    indexes = {}
    writing = []
    for slot, mode in enumerate(rotation(number)):
        raw, bill = build(mode, engines[mode.split("_")[0]], shelf)
        indexes[mode] = Index(shelf, library, raw)
        writing.append(dict(book=m["book"], slot=slot, **bill))
    size = indexes["dense"].size()
    check(all(idx.size() == size for idx in indexes.values()))
    log = dict(book=m["book"], input=m["input"], parsing=parsed - t, setup=elapsed, **size)
    print(
        "prepared", m["book"], [(r["mode"], round(r["encoding"], 3)) for r in writing], flush=True
    )
    return book, indexes, log, writing


def measure(m, number, c, engines, trees, settings, sequence, pilot=False):
    book, index, info, writing = read_book(m, engines, number)
    received, costs, traces = {}, [], []
    check(sorted(sequence) == sorted(settings))
    for j, key in enumerate(sequence):
        mode, rule = settings[key]
        if mode == "dense":
            reply = lazy(rule, c, index[mode], book.questions)
        else:
            reply = contextual(
                rule,
                engines[mode.split("_")[0]],
                c.reader,
                trees[mode],
                index[mode],
                book.questions,
            )
        check(reply.stats["method"] == rule.name)
        stats = dict(reply.stats, method=key)
        costs.append(dict(book=m["book"], order=j, **stats))
        received[key] = reply
        print(m["book"], j + 1, key, stats["pairs"], round(stats["seconds"], 4), flush=True)
    t = clock()
    first = {}
    for key, (mode, policy) in settings.items():
        local = received[key]
        if policy.family != "fixed" or pilot:
            n = local.proof.audit(local.inputs)
            traces.append(dict(book=m["book"], method=key, verified=n))
        a = local.inputs["ids"]
        check(np.array_equal(a, first.setdefault(mode, a)))
    info["audit"] = clock() - t
    return dict(book=info, cost=costs, checks=traces, writing=writing), join(
        [received[k].inputs for k in settings]
    )


def record(m, number, c, engines, trees, settings, sequence):
    name = HOME / (m["book"] + "-live.npz")
    log = name.with_suffix(".json")
    if not log.exists():
        r, x = measure(m, number, c, engines, trees, settings, sequence)
        tmp = name.with_suffix(".stage")
        save(False, tmp, x)
        tmp.replace(name)
        r["book"].update(views=digest(name), size=name.stat().st_size)
        with log.open("x") as f:
            json.dump(r, f)
    info = json.loads(log.read_bytes())
    summary = info["book"]
    check(summary["views"] == digest(name) and summary["size"] == name.stat().st_size)
    check(summary["input"] == m["input"] and summary["book"] == m["book"])
    check([k["method"] for k in info["cost"]] == sequence)
    check(tuple(k["mode"] for k in info["writing"]) == rotation(number))
    return info, arrays(name)


def systems():
    import mlx.core as mx

    from src.net import Net
    from src.pool_engine import Engine

    c, bill = components()
    start = clock()
    engines = {"dense": QueryEngine(Net("bge", mx.float16))}
    mx.synchronize()
    bill.update(writer=clock() - start)
    for k in WRITERS:
        start = clock()
        engines[k] = Engine(k, fetch(k))
        mx.synchronize()
        bill[k] = clock() - start
    start = clock()
    trees = {k: models(k) for k in ONE}
    bill.update(profiles=clock() - start)
    return c, engines, trees, bill


def run(pilot):
    check_seals(
        "POOL-LIVE-PLAN",
        "POOL-LIVE-CODE",
        "POOL-CORE",
        "POOL-CHOICE",
        "POOL-SELECT-CODE",
        "POOL-REPORT",
        "POOL-FIT-CODE",
        "POOL-FIT",
        "PUNCT-CODE",
        "PUNCT-REPORT",
        "SPARSE-LIVE-CODE",
        "SPARSE-LIVE-DELIVERIES",
        "SPARSE-CORE",
        "DEFER-LIVE-CODE",
        "DEFER-CORE",
    )
    settings, primary = schedule()
    c, engines, trees, bill = systems()
    bill.update(primary=primary)
    first = catalog("train")[0]
    start = clock()
    exam, _ = measure(first, 0, c, engines, trees, settings, list(settings), True)
    bill["warm"] = clock() - start
    print("warm", round(bill["warm"], 3), flush=True)
    if pilot:
        name = TABLE + "pilot"
        check(not (RESULTS / (name + ".csv")).exists())
        for key, data in (
            ("", exam["cost"]),
            ("_checks", exam["checks"]),
            ("_writing", exam["writing"]),
            ("_device", [bill]),
        ):
            write(name + key, data)
        return
    check_seals("POOL-LIVE-PILOT")
    check(not FINAL.exists() and not (RESULTS / (TABLE + "times.csv")).exists())
    spine = catalog("test")
    output, logs, costs, audits, writers = {}, [], [], [], []
    for number, (m, sequence) in enumerate(orders(spine, settings)):
        k = m["book"]
        receipt, output[k] = record(m, number, c, engines, trees, settings, sequence)
        logs.append(receipt["book"])
        costs += receipt["cost"]
        audits += receipt["checks"]
        writers += receipt["writing"]
        print("written", len(output), k, receipt["book"]["views"][:16], flush=True)
    ids = [m["book"] for m in spine]
    batch = join([output[k] for k in ids])
    batch.update(book=np.array(ids, "i4"), methods=np.array(list(settings)))
    save(False, FINAL, batch)
    bill.update(books=len(logs), sha=digest(FINAL), archive=FINAL.stat().st_size)
    for k, data in (
        ("device", [bill]),
        ("books", logs),
        ("checks", audits),
        ("writing", writers),
        ("times", costs),
    ):
        write(TABLE + k, data)
    print("finished", bill, flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"]))
    run(sys.argv[1] == "pilot")
