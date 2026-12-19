"""Fresh question service on previously prepared books. No answers or labels here."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, OUT, RESULTS
from src.grove import MODEL, SOURCE
from src.guten import Shelf, check
from src.guten_service import Index
from src.guten_terms import Dictionary
from src.pool import memory
from src.pool_service import contextual, fingerprint
from src.punct import Packed
from src.sparse_budget import INDEX
from src.spruce import Compiled
from src.spruce_service import Live, serve
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .defer_live import orders
from .guten_capture import fingerprint as weights
from .guten_data import catalog, inputs
from .guten_reveal import join
from .pool_data import fetch
from .pool_fit import models
from .pool_select import choices
from .pool_write import path
from .reader_replay import records
from .spruce_host import match
from .veto_views import arrays, save

TABLE = "spruce_live_"
HOME = CACHE / "spruce"
FINAL = OUT / "spruce-live.npz"
PRIMARY = "next_1_8_6"
TRANSFER = "second_1_8_5"
ADAPT = (PRIMARY, TRANSFER)
BEFORE = "original."


def board():
    check(choices()[1] == (SOURCE, PRIMARY))
    return {
        k: INDEX[k.removeprefix(BEFORE)]
        for k in (*ADAPT, *(BEFORE + t for t in ADAPT), *(f"fixed{i}" for i in range(8)))
    }


def open_index(m, r):
    check(m["book"] == r["book"] and r["model"] == MODEL and r["input"] == m["input"])
    f = path(m, MODEL)
    check(int(r["size"]) == f.stat().st_size and r["sha"] == digest(f))
    start = clock()
    book = inputs(m)
    with np.load(f, allow_pickle=False) as g:
        # memory requests just the two prepared arrays. Do not fetch stored question vectors.
        raw = memory(g, "late")
    shelf = Shelf.build(book.chunks)
    idx = Index(shelf, (Packed.build(shelf), Dictionary.build(shelf)), raw)
    elapsed = clock() - start
    size = idx.size()
    check(int(r["retained"]) == size["vectors"])
    return (
        idx,
        book.questions,
        dict(
            book=m["book"],
            input=r["input"],
            source=r["sha"],
            memory=fingerprint(raw),
            setup=elapsed,
            **size,
        ),
    )


def setup():
    import mlx.core as mx

    from src.net import Net
    from src.pool_engine import Engine

    ref = weights(["reader", "msmarco", "ettin"])
    check(ref == records("guten_device")[0]["models"])
    t = clock()
    engine = Engine(MODEL, fetch(MODEL))
    reader = Net("reader", mx.float16)
    mx.synchronize()
    u = clock()
    old = models(SOURCE)
    v = clock()
    new = Compiled(old)
    w = clock()
    return (engine, reader, old, new), dict(models=ref, neural=u - t, original=v - u, compile=w - v)


def validate(replies, index, keys):
    output = []
    h = replies[PRIMARY].inputs["ids"]
    for k in keys:
        v = replies[k]
        check(np.array_equal(v.inputs["ids"], h) and v.proof.index is index)
    for k in ADAPT:
        v = replies[k]
        a = replies[BEFORE + k]
        match(a, v)
        check(set(a.proof.context) == set(v.proof.context))
        for name, x in a.proof.context.items():
            check(np.array_equal(x, v.proof.context[name]), name)
        for t in (
            "padded",
            "batches",
            "question_tokens",
            "question_padded",
            "split",
            "bytes",
            "words",
        ):
            check(v.stats[t] == a.stats[t])
        n = v.proof.audit(v.inputs)
        output.append(dict(method=k, verified=n, matched=h.size))
    return output


def measure(m, r, suite, settings, order):
    index, questions, info = open_index(m, r)
    engine, reader, old, new = suite
    replies, rows = {}, []
    check(sorted(order) == sorted(settings))
    for j, k in enumerate(order):
        rule = settings[k]
        if k.startswith(BEFORE):
            result = contextual(rule, engine, reader, old, index, questions)
        else:
            result = serve(
                rule, Live(engine, reader, index.shelf, questions), new, index, questions, True
            )
        replies[k] = result
        check(result.stats["method"] == rule.name)
        rows.append(dict(book=m["book"], order=j, **dict(result.stats, method=k)))
        print(
            m["book"],
            j + 1,
            k,
            result.stats["pairs"],
            round(result.stats["seconds"], 5),
            flush=True,
        )
    t = clock()
    checks = validate(replies, index, settings)
    info.update(audit=clock() - t)
    return dict(book=info, cost=rows, checks=[dict(book=m["book"], **a) for a in checks]), join(
        [replies[k].inputs for k in settings]
    )


def record(m, r, suite, settings, order):
    name = HOME / (m["book"] + "-live.npz")
    log = name.with_suffix(".json")
    if not log.exists():
        receipt, x = measure(m, r, suite, settings, order)
        tmp = name.with_suffix(".pending")
        save(False, tmp, x)
        tmp.replace(name)
        receipt["book"].update(views=digest(name), size=name.stat().st_size)
        with log.open("x") as f:
            json.dump(receipt, f)
    info = json.loads(log.read_bytes())
    summary = info["book"]
    check(summary["views"] == digest(name) and summary["size"] == name.stat().st_size)
    check(
        summary["source"] == r["sha"]
        and summary["input"] == m["input"]
        and summary["book"] == m["book"]
    )
    check([k["method"] for k in info["cost"]] == order)
    return info, arrays(name)


def run(pilot):
    check_seals(
        "SPRUCE-CORE",
        "SPRUCE-LIVE-PLAN",
        "SPRUCE-LIVE-CODE",
        "SPRUCE-HOST-CODE",
        "SPRUCE-HOST",
        "SPRUCE-HOST-REPORT",
        "POOL-CORE",
        "POOL-WRITE-CODE",
        "POOL-WRITE",
        "POOL-CHOICE",
        "POOL-SELECT-CODE",
        "POOL-FIT-CODE",
        "POOL-FIT",
        "PUNCT-CODE",
        "DEFER-LIVE-CODE",
        "DEFER-CORE",
        "GUTEN-JOINT",
        "GUTEN-SESSION",
        "POOL-LIVE-CODE",
        "POOL-LIVE-REPORT",
    )
    settings = board()
    suite, bill = setup()
    files = {r["book"]: r for r in records("pool_write") if r["model"] == MODEL}
    check(len(settings) == 12 and len(files) == 100)
    first = catalog("train")[0]
    t = clock()
    warm, _ = measure(first, files[first["book"]], suite, settings, list(settings))
    bill.update(warm=clock() - t)
    print("warm", bill, flush=True)
    if pilot:
        name = TABLE + "pilot"
        for k, r in (("", warm["cost"]), ("_checks", warm["checks"]), ("_device", [bill])):
            check(not (RESULTS / (name + k + ".csv")).exists())
            write(name + k, r)
        return
    check_seals("SPRUCE-LIVE-PILOT")
    HOME.mkdir(exist_ok=True, parents=True)
    check(not FINAL.exists() and not (RESULTS / (TABLE + "times.csv")).exists())
    logs, costs, audits, results = [], [], [], {}
    spine = catalog("test")
    for m, sequence in orders(spine, settings):
        key = m["book"]
        r, results[key] = record(m, files[key], suite, settings, sequence)
        logs.append(r["book"])
        costs += r["cost"]
        audits += r["checks"]
        print("written", len(results), key, logs[-1]["views"][:16], flush=True)
    ids = [m["book"] for m in spine]
    batch = join([results[k] for k in ids])
    batch.update(book=np.array(ids, "i4"), methods=np.array(list(settings)))
    save(False, FINAL, batch)
    bill.update(books=len(logs), sha=digest(FINAL), archive=FINAL.stat().st_size)
    for k, data in (("device", [bill]), ("books", logs), ("checks", audits), ("times", costs)):
        write(TABLE + k, data)
    print("finished", bill, flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"]))
    run(sys.argv[1] == "pilot")
