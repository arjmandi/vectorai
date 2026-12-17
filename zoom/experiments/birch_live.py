"""Fresh question service on previously prepared books. No answers or labels here."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.birch import BASE, METHODS, SHAPES, Count, suite
from src.data import CACHE, OUT, RESULTS
from src.grove import MODEL, SOURCE
from src.guten import check
from src.spruce import Compiled
from src.spruce_service import Live, serve
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .birch_board import OLD, board
from .birch_fit import models
from .common import write
from .defer_live import orders
from .guten_capture import fingerprint as weights
from .guten_data import catalog
from .guten_reveal import join
from .pool_data import fetch
from .pool_fit import models as older
from .reader_replay import records
from .spruce_live import open_index
from .veto_views import arrays, save

TABLE = "birch_live_"
HOME = CACHE / "birch-live"
FINAL = OUT / "birch-live.npz"


def setup(settings):
    import mlx.core as mx

    from src.pool_engine import Engine

    ref = weights(["reader", "msmarco", "ettin"])
    check(ref == records("guten_device")[0]["models"])
    t = clock()
    engine = Engine(MODEL, fetch(MODEL))
    nets, table = suite(records("shortcut_winners"))
    mx.synchronize()
    u = clock()
    check([{k: str(v) for k, v in r.items()} for r in table] == records("birch_capture_models"))
    check(set(k for k, _ in settings.values()) == set((*METHODS, OLD)))
    nets[OLD] = nets[BASE]
    original = {k: models(k) for k in METHODS}
    original[OLD] = older(SOURCE)
    v = clock()
    fast = {k: Compiled(net) for k, net in original.items()}
    w = clock()
    return (engine, nets, fast), dict(
        models=ref,
        neural=u - t,
        original=v - u,
        compile=w - v,
        memory=sum(r["memory"] for r in table),
    )


def charge(reader, x, info):
    observed = x["history"] > 0
    work = x["work"][observed]
    check(not x["work"][~observed].any())
    if not len(work):
        check(
            not reader.shapes
            and not any(info[k] for k in ("pairs", "calls", "batches", "tokens", "padded"))
        )
        return dict(macs=0, issued=0, longest=0, squares=0)
    cost = reader.usage(work[:, None, :], info)
    return dict(
        **cost,
        longest=max(t for _, t in reader.shapes),
        squares=sum(m * n * n for m, n in reader.shapes),
    )


def measure(m, r, suite, settings, order):
    index, questions, info = open_index(m, r)
    engine, nets, predictors = suite
    replies, rows = {}, []
    check(sorted(order) == sorted(settings))
    for j, k in enumerate(order):
        mode, rule = settings[k]
        reader = Count(nets[mode], SHAPES[BASE if mode == OLD else mode])
        reply = serve(
            rule,
            Live(engine, reader, index.shelf, questions),
            predictors[mode],
            index,
            questions,
            True,
        )
        replies[k] = reply
        check(reply.stats["method"] == rule.name)
        extra = charge(reader, reply.inputs, reply.stats)
        rows.append(dict(book=m["book"], order=j, **dict(reply.stats, method=k), **extra))
        print(
            m["book"], j + 1, k, reply.stats["pairs"], round(reply.stats["seconds"], 5), flush=True
        )
    t = clock()
    checks = []
    initial = next(iter(replies.values())).inputs["ids"]
    for k, (_, rule) in settings.items():
        v = replies[k]
        check(np.array_equal(v.inputs["ids"], initial) and v.proof.index is index)
        if rule.family != "fixed":
            tested = v.proof.audit(v.inputs)
            checks.append(dict(book=m["book"], method=k, verified=tested, matched=initial.size))
    info.update(audit=clock() - t)
    return dict(book=info, cost=rows, checks=checks), join([replies[k].inputs for k in settings])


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
        "BIRCH-PLAN",
        "BIRCH-BOARD",
        "BIRCH-BOARD-CODE",
        "BIRCH-REPORT",
        "BIRCH-LIVE-PLAN",
        "BIRCH-LIVE-CODE",
        "BIRCH-FIT-CODE",
        "BIRCH-FIT",
        "BIRCH-CAPTURE",
        "BIRCH-CODE",
        "SPRUCE-CORE",
        "SPRUCE-LIVE-CODE",
        "SPRUCE-LIVE-REPORT",
        "POOL-CORE",
        "POOL-WRITE-CODE",
        "POOL-WRITE",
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
    suite, bill = setup(settings)
    files = {r["book"]: r for r in records("pool_write") if r["model"] == MODEL}
    check(len(settings) == 60 and len(files) == 100)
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
    check_seals("BIRCH-LIVE-PILOT")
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
