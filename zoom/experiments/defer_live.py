"""Independent, real service calls ordered within book. No answer file is opened here."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.defer_service import QueryEngine, compare, method, schedule
from src.guten import check
from src.guten_service import Components
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .defer_val import choices
from .guten_data import ROOT, catalog
from .guten_live import open_book, setup
from .guten_reveal import join
from .reader_replay import records
from .veto_views import save

SEED = 201230
TABLE = "defer_live_"
FINAL = OUT / "defer-live.npz"


def orders(spine, names):
    n = len(names)
    check(n > 0 and len(spine) % n == 0 and len(set(names)) == n)
    rng = np.random.default_rng(SEED)
    for i in range(0, len(spine), n):
        group = rng.permutation(list(names)).tolist()
        for u, j in enumerate(rng.permutation(n).tolist()):
            yield spine[i + j], group[u:] + group[:u]


def components():
    import mlx.core as mx

    from src.net import Net

    reference, meta = setup()
    start = clock()
    engine = QueryEngine(Net("bge", mx.float32))
    mx.synchronize()
    check(engine.prefix == reference.question.prefix)
    meta.update(query=clock() - start)
    return Components(engine, reference.reader, reference.models, reference.delta), meta


def measure(m, receipt, c, rules, settings, order):
    book, index, log = open_book(m, receipt)
    answers = {}
    costs = []
    check(set(order) == set(settings) and len(order) == len(settings))
    for j, key in enumerate(order):
        reply = method(settings[key], c, index, book.questions)
        answers[key] = reply
        stats = reply.stats
        check(key == stats["method"])
        costs.append(dict(book=m["book"], order=j, **stats))
        print(
            m["book"],
            j + 1,
            key,
            stats["pairs"],
            stats["rounds"],
            stats["tokens"],
            round(stats["seconds"], 4),
            flush=True,
        )
    t = clock()
    checked, drift = compare(answers, rules)
    log.update(verification=clock() - t)
    table = [dict(book=m["book"], **a) for a in checked]
    output = join([answers[k].inputs for k in settings])
    return dict(book=log, cost=costs, checks=table, drift=dict(book=m["book"], **drift)), output


def record(m, receipt, c, rules, settings, order):
    log = ROOT / (m["book"] + "-defer.json")
    file = log.with_suffix(".npz")
    if not log.exists():
        info, data = measure(m, receipt, c, rules, settings, order)
        temp = file.with_suffix(".stage")
        with temp.open("xb") as h:
            np.savez_compressed(h, **data)
        temp.replace(file)
        info["book"].update(views=digest(file), size=file.stat().st_size)
        with log.open("x") as h:
            json.dump(info, h)
    r = json.loads(log.read_bytes())
    summary = r["book"]
    check(summary["views"] == digest(file) and summary["size"] == file.stat().st_size)
    check(
        summary["input"] == m["input"]
        and summary["source"] == receipt["sha"]
        and summary["book"] == m["book"]
    )
    check([k["method"] for k in r["cost"]] == order)
    with np.load(file) as h:
        return r, dict(h)


def run(stage):
    check_seals(
        "DEFER-CORE",
        "DEFER-PLAN",
        "DEFER-LIVE-PLAN",
        "DEFER-LIVE-CODE",
        "DEFER-REPORT",
        "DEFER-VAL-CODE",
        "DEFER-CHOICE",
        "GUTEN-LIVE-CODE",
        "GUTEN-LIVE-DELIVERIES",
    )
    rules, primary = choices()
    settings = schedule(rules)
    table = {r["book"]: r for r in records("guten_bge")}
    c, meta = components()
    meta.update(primary=primary)
    m = catalog("train")[0]
    start = clock()
    proof, _ = measure(m, table[m["book"]], c, rules, settings, list(settings))
    meta.update(warm=clock() - start)
    print("warm", proof["checks"], flush=True)
    if stage == "pilot":
        out = TABLE + "pilot"
        check(not (RESULTS / (out + ".csv")).exists())
        write(out, proof["cost"])
        write(out + "_checks", proof["checks"])
        write(out + "_device", [meta])
        return
    check_seals("DEFER-LIVE-PILOT")
    check(not FINAL.exists() and not (RESULTS / (TABLE + "times.csv")).exists())
    logs, bills, audits, drifts = [], [], [], []
    archive = {}
    for m, sequence in orders(catalog("test"), settings):
        key = m["book"]
        receipt, views = record(m, table[key], c, rules, settings, sequence)
        logs.append(receipt["book"])
        bills += receipt["cost"]
        audits += receipt["checks"]
        drifts.append(receipt["drift"])
        archive[key] = views
        print("written", len(archive), key, receipt["book"]["views"][:16], flush=True)
    ids = [m["book"] for m in catalog("test")]
    outputs = join([archive[k] for k in ids])
    outputs["book"] = np.asarray(ids, "i4")
    outputs["methods"] = np.array(list(settings))
    save(False, FINAL, outputs)
    meta.update(books=len(logs), sha=digest(FINAL), archive=FINAL.stat().st_size)
    for k, data in (
        ("device", [meta]),
        ("books", logs),
        ("checks", audits),
        ("drift", drifts),
        ("times", bills),
    ):
        write(TABLE + k, data)
    print("finished", meta, flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"]))
    run(sys.argv[1])
