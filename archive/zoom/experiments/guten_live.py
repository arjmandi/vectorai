"""Whole new question batches. The book encoder runs once. No prepared query results."""

import hashlib
import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, OUT, RESULTS
from src.fable_encoder import Engine
from src.guten import check
from src.guten_estimate import Models
from src.guten_service import Components, Index, compare, serve
from src.guten_session import READERS
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_capture import fingerprint
from .guten_data import ROOT, catalog, inputs
from .guten_encode import paths as vectors
from .guten_fit import FILE
from .guten_forecast import verify
from .guten_reveal import DECISION, join
from .reader_replay import records

SEED = 201220
FINAL = OUT / "guten-live.npz"
TABLE = "guten_live_"


def orders(spine):
    rng = np.random.default_rng(SEED)
    k = len(READERS)
    check(len(spine) % k == 0)
    for i in range(0, len(spine), k):
        methods = rng.permutation(READERS).tolist()
        for u, j in enumerate(rng.permutation(k).tolist()):
            yield spine[i + j], methods[u:] + methods[:u]


def setup():
    import mlx.core as mx

    from src.net import Net

    t = clock()
    verify()
    check_seals(
        "GUTEN-SERVICE",
        "GUTEN-SESSION",
        "GUTEN-TIMING-CODE",
        "GUTEN-TIMING-PLAN",
        "GUTEN-INSPECTION-CHOICE",
        "GUTEN-ACQUIRE",
        "GUTEN-INSPECT",
        "GUTEN-BGE",
        "GUTEN-PEAKS",
        "GUTEN-JOINT",
        "GUTEN-RANKER",
        "GUTEN-ENCODER",
        "GUTEN-LIVE-CODE",
    )
    choice = json.loads(DECISION.read_bytes())
    check(choice["cap"] == "cap2")
    engine = Engine(CACHE / "bge", False)
    enc = hashlib.sha256(json.dumps(engine.files, sort_keys=True).encode()).hexdigest()
    nets = fingerprint(["reader", "msmarco", "ettin"])
    check(nets == records("guten_device")[0]["models"])
    check(all(r["model"] == enc for r in records("guten_bge")))
    components = Components(engine, Net("reader", mx.float16), Models(FILE), 2)
    mx.synchronize()
    return components, dict(models=nets, encoder=enc, seconds=clock() - t)


def open_book(m, receipt):
    t0 = clock()
    book = inputs(m)
    file, _ = vectors(m["book"])
    check(receipt["input"] == m["input"] and digest(file) == receipt["sha"])
    with np.load(file) as h:
        raw = {k: h[k] for k in ("passage", "child")}
    t1 = clock()
    index = Index.open(book.chunks, raw)
    t2 = clock()
    return (
        book,
        index,
        dict(
            book=m["book"],
            input=m["input"],
            source=receipt["sha"],
            open=t1 - t0,
            setup=t2 - t1,
            index=t2 - t0,
            encode=float(receipt["passage_seconds"]) + float(receipt["child_seconds"]),
            **index.size(),
        ),
    )


def measure(m, receipt, device, order):
    book, index, log = open_book(m, receipt)
    answers = {}
    results = []
    for j, k in enumerate(order):
        r = serve(k, device, index, book.questions)
        answers[k] = r
        stats = r.stats
        results.append(dict(book=m["book"], order=j, **stats))
        print(
            m["book"],
            j + 1,
            k,
            stats["pairs"],
            stats["rounds"],
            stats["tokens"],
            round(stats["seconds"], 4),
            flush=True,
        )
    paired = [dict(book=m["book"], **a) for a in compare(answers)]
    output = join([answers[k].inputs for k in READERS])
    return dict(book=log, cost=results, checks=paired), output


def record(m, receipt, device, order):
    log = ROOT / (m["book"] + "-service.json")
    file = log.with_suffix(".npz")
    if not log.exists():
        info, data = measure(m, receipt, device, order)
        temp = file.with_suffix(".pending")
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **data)
        temp.replace(file)
        info["book"].update(views=digest(file), size=file.stat().st_size)
        log.write_text(json.dumps(info) + "\n")
    receipt_file = json.loads(log.read_bytes())
    r = receipt_file["book"]
    check(
        r["views"] == digest(file)
        and r["size"] == file.stat().st_size
        and r["source"] == receipt["sha"]
    )
    check(m["input"] == r["input"] and m["book"] == r["book"])
    check([s["method"] for s in receipt_file["cost"]] == order)
    with np.load(file) as f:
        return receipt_file, dict(f)


def run(mode):
    check(mode in ("pilot", "run"))
    components, meta = setup()
    table = {r["book"]: r for r in records("guten_bge")}
    m = catalog("train")[0]
    t = clock()
    proof, _ = measure(m, table[m["book"]], components, READERS)
    meta.update(warm=clock() - t)
    print("warm", proof["checks"], flush=True)
    if mode == "pilot":
        out = "guten_live_pilot"
        check(not (RESULTS / (out + ".csv")).exists())
        write(out, proof["cost"])
        write(out + "_checks", proof["checks"])
        return
    check_seals("GUTEN-LIVE-PILOT", "GUTEN-TEST-ORDERS", "GUTEN-TEST-VIEWS")
    check(not FINAL.exists() and not (RESULTS / (TABLE + "times.csv")).exists())
    logs = []
    bills = []
    audits = []
    archive = {}
    for m, schedule in orders(catalog("test")):
        k = m["book"]
        receipt, views = record(m, table[k], components, schedule)
        logs.append(receipt["book"])
        bills += receipt["cost"]
        audits += receipt["checks"]
        archive[k] = views
        print("written", len(archive), k, receipt["book"]["views"][:16], flush=True)
    ids = [m["book"] for m in catalog("test")]
    outputs = join([archive[k] for k in ids])
    outputs["book"] = np.asarray(ids, "i4")
    outputs["methods"] = np.array(READERS)
    with FINAL.open("xb") as h:
        np.savez_compressed(h, **outputs)
    with np.load(FINAL) as h:
        check(
            set(outputs) == set(h.files)
            and all(np.array_equal(a, h[k]) for k, a in outputs.items())
        )
    meta.update(books=len(logs), sha=digest(FINAL), archive=FINAL.stat().st_size)
    write(TABLE + "device", [meta])
    write(TABLE + "books", logs)
    write(TABLE + "checks", audits)
    write(TABLE + "times", bills)
    print("finished", meta, flush=True)


if __name__ == "__main__":
    check(len(sys.argv) == 2)
    run(sys.argv[1])
