"""Online trials of two writers and the same three-width book request."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.defer import fixed
from src.defer_service import QueryEngine, lazy
from src.guten import Shelf, check
from src.guten_clauses import inputs as geometry
from src.guten_service import Index
from src.sparse_budget import INDEX
from src.sparse_service import lexical
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .defer_live import components, orders
from .defer_val import choices
from .guten_data import catalog, inputs
from .guten_reveal import join
from .reader_replay import records
from .sparse_fit import models
from .sparse_select import choices as sparse_choices
from .sparse_write import HOME, prepare, restore
from .veto_views import arrays, save

TABLE = "sparse_live_"
FINAL = OUT / "sparse-live.npz"
PRIMARY = "dense.second_1_8_5"
ALL = "dense.fixed32"


def schedule():
    opt, _ = choices()
    options, primary = sparse_choices()
    check(primary == ("product", "initial_1_8_12"))
    agenda = [("dense", p) for p in [*opt, *map(fixed, (3, 4, 5, 6, 32))]]
    for mode, j in (("product", 8), ("pair", 32)):
        agenda.extend(((mode, INDEX[options[mode][1]]), (mode, fixed(j))))
    board = {k + "." + p.name: (k, p) for k, p in agenda}
    check(len(board) == 12 and PRIMARY in board and ALL in board)
    return board


def read_book(m, written, pilot):
    t = clock()
    book = inputs(m)
    opened = clock() - t
    if pilot:
        import mlx.core as mx

        from src.net import Net

        arrays, bill = prepare(QueryEngine(Net("bge", mx.float16)), book.chunks)
        source = "warm"
        seconds = bill["seconds"]
        read = 0.0
    else:
        t = clock()
        arrays = restore(m, written)
        read = clock() - t
        source = written["sha"]
        seconds = float(written["seconds"])
    t = clock()
    shelf = Shelf.build(book.chunks)
    idx = Index(shelf, geometry(shelf), {})
    elapsed = clock() - t
    dense = Index(shelf, idx.library, arrays)
    log = dict(
        book=m["book"],
        input=m["input"],
        source=source,
        parsing=opened,
        setup=elapsed,
        load=read,
        encoding=seconds,
        **dense.size(),
    )
    return book, {"dense": dense, "pair": idx, "product": idx}, log


def measure(m, written, c, trees, settings, sequence, pilot=False):
    book, index, info = read_book(m, written, pilot)
    received, costs, traces = {}, [], []
    check(sorted(sequence) == sorted(settings))
    for j, key in enumerate(sequence):
        mode, rule = settings[key]
        if mode == "dense":
            reply = lazy(rule, c, index[mode], book.questions)
        else:
            reply = lexical(rule, c.reader, trees[mode], index[mode], book.questions)
        check(reply.stats["method"] == rule.name)
        stats = dict(reply.stats, method=key)
        costs.append(dict(book=m["book"], order=j, **stats))
        received[key] = reply
        print(m["book"], j + 1, key, stats["pairs"], round(stats["seconds"], 4), flush=True)
    t = clock()
    for key, (mode, policy) in settings.items():
        local = received[key]
        if key == PRIMARY or (mode != "dense" and policy.family != "fixed") or pilot:
            n = local.proof.audit(local.inputs)
            traces.append(dict(book=m["book"], method=key, verified=n))
        a = local.inputs
        check(
            all(
                np.array_equal(a["ids"], received[name].inputs["ids"])
                for name, (other, _) in settings.items()
                if other == mode
            )
        )
    info["audit"] = clock() - t
    return dict(book=info, cost=costs, checks=traces), join([received[k].inputs for k in settings])


def record(m, written, c, trees, settings, sequence):
    name = HOME / (m["book"] + "-live.npz")
    log = name.with_suffix(".json")
    if not log.exists():
        r, x = measure(m, written, c, trees, settings, sequence)
        tmp = name.with_suffix(".stage")
        save(False, tmp, x)
        tmp.replace(name)
        r["book"].update(views=digest(name), size=name.stat().st_size)
        with log.open("x") as f:
            json.dump(r, f)
    info = json.loads(log.read_bytes())
    summary = info["book"]
    check(summary["views"] == digest(name) and summary["size"] == name.stat().st_size)
    check(
        summary["input"] == m["input"]
        and summary["book"] == m["book"]
        and summary["source"] == written["sha"]
    )
    check([k["method"] for k in info["cost"]] == sequence)
    return info, arrays(name)


def run(pilot):
    check_seals(
        "SPARSE-LIVE-PLAN",
        "SPARSE-LIVE-CODE",
        "SPARSE-CORE",
        "SPARSE-WRITE",
        "SPARSE-WRITE-CODE",
        "SPARSE-CHOICE",
        "SPARSE-REPORT",
        "SPARSE-FIT-CODE",
        "SPARSE-FIT",
        "DEFER-LIVE-DELIVERIES",
        "DEFER-LIVE-CODE",
        "DEFER-CORE",
    )
    board = schedule()
    c, bill = components()
    start = clock()
    trees = {k: models(k) for k in ("pair", "product")}
    bill.update(sparse=clock() - start, primary=PRIMARY)
    first = catalog("train")[0]
    start = clock()
    exam, _ = measure(first, None, c, trees, board, list(board), True)
    bill["warm"] = clock() - start
    print("warm", round(bill["warm"], 3), flush=True)
    if pilot:
        name = TABLE + "pilot"
        check(not (RESULTS / (name + ".csv")).exists())
        write(name, exam["cost"])
        write(name + "_checks", exam["checks"])
        write(name + "_device", [bill])
        return
    check_seals("SPARSE-LIVE-PILOT")
    check(not FINAL.exists() and not (RESULTS / (TABLE + "times.csv")).exists())
    source = {r["book"]: r for r in records("sparse_write")}
    spine = catalog("test")
    output, logs, costs, audits = {}, [], [], []
    for m, sequence in orders(spine, board):
        k = m["book"]
        receipt, output[k] = record(m, source[k], c, trees, board, sequence)
        logs.append(receipt["book"])
        costs += receipt["cost"]
        audits += receipt["checks"]
        print("written", len(output), k, receipt["book"]["views"][:16], flush=True)
    ids = [m["book"] for m in spine]
    batch = join([output[k] for k in ids])
    batch.update(book=np.array(ids, "i4"), methods=np.array(list(board)))
    save(False, FINAL, batch)
    bill.update(books=len(logs), sha=digest(FINAL), archive=FINAL.stat().st_size)
    for k, data in (("device", [bill]), ("books", logs), ("checks", audits), ("times", costs)):
        write(TABLE + k, data)
    print("finished", bill, flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"]))
    run(sys.argv[1] == "pilot")
