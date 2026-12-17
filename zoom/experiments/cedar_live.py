"""Fresh service for the two planning systems and their fixed alternatives."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.birch import BASE, SHAPES, Count
from src.cedar_schedule import panel, reconstruct
from src.cedar_service import serve
from src.data import CACHE, OUT, RESULTS
from src.grove import MODEL
from src.guten import check
from src.larch import train
from src.spruce_service import Live
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .birch_live import charge
from .cedar_select import choices
from .common import write
from .defer_live import orders
from .guten_data import catalog
from .guten_reveal import join
from .larch_select import choices as laws
from .larch_select import training
from .reader_replay import records
from .spruce_live import open_index
from .spruce_live import setup as standard
from .veto_views import arrays, save

TABLE = "cedar_live_"
HOME = CACHE / "cedar-live"
FINAL = OUT / "cedar-live.npz"


def board():
    return panel(*choices(), laws())


def describe(settings):
    return [
        dict(
            service=name,
            method=p.rule.name,
            policy=p.rule.family,
            solver=p.solver,
            bins=p.bins,
            primary=int(k == 0),
            fixed=int(p.family == "fixed"),
            minimum=p.minimum,
            maximum=p.maximum,
        )
        for k, (name, p) in enumerate(settings.items())
    ]


def learning(settings):
    sample = training()
    fields = dict.fromkeys(p.rule.field for p in settings.values() if p.solver == "heat")
    return {f: train(f, *sample[f.source])[0] for f in fields}


def setup(settings):
    (engine, net, _, models), bill = standard()
    t = clock()
    learned = learning(settings)
    bill.update(fit=clock() - t, fields=len(learned))
    return (engine, net, models, learned), bill


def measure(m, r, suite, settings, order):
    index, questions, info = open_index(m, r)
    engine, net, models, learned = suite
    replies, rows = {}, []
    check(sorted(order) == sorted(settings))
    for j, k in enumerate(order):
        rule = settings[k]
        reader = Count(net, SHAPES[BASE])
        reply = serve(
            rule, Live(engine, reader, index.shelf, questions), models, index, questions, learned
        )
        replies[k] = reply
        check(reply.stats["method"] == k)
        extra = charge(reader, reply.inputs, reply.stats)
        rows.append(dict(book=m["book"], order=j, **reply.stats, **extra))
        print(
            m["book"], j + 1, k, reply.stats["pairs"], round(reply.stats["seconds"], 5), flush=True
        )
    t = clock()
    checks = []
    initial = next(iter(replies.values())).inputs
    for k, rule in settings.items():
        v = replies[k]
        x = v.inputs
        check(np.array_equal(x["ids"], initial["ids"]) and v.proof.index is index)
        visits = reconstruct(rule, learned, x["prior"], x["paid"], x["history"])
        check(visits == v.stats["pairs"])
        tested = v.proof.audit(x) if rule.family != "fixed" else 0
        checks.append(
            dict(
                book=m["book"],
                method=k,
                verified=tested,
                matched=x["ids"].size,
                visits=visits,
                prior_changes=int(np.count_nonzero(x["prior"] != initial["prior"])),
            )
        )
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
        "CEDAR-CHOICE",
        "CEDAR-CORE",
        "CEDAR-LIVE-PLAN",
        "CEDAR-LIVE-CODE",
        "CEDAR-LIVE-RULES",
        "ALDER-CORE",
        "ALDER-READ",
        "LARCH-CHOICE",
        "LARCH-CORE",
        "LARCH-SELECT-CODE",
        "BIRCH-LIVE-CODE",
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
    if not pilot:
        check_seals("CEDAR-LIVE-BOARD")
        check(
            records(TABLE + "board")
            == [{k: str(v) for k, v in x.items()} for x in describe(settings)]
        )
    suite, bill = setup(settings)
    files = {r["book"]: r for r in records("pool_write") if r["model"] == MODEL}
    check(len(settings) == 30 and len(files) == 100)
    first = catalog("train")[0]
    t = clock()
    warm, _ = measure(first, files[first["book"]], suite, settings, list(settings))
    bill.update(warm=clock() - t)
    print("warm", bill, flush=True)
    if pilot:
        name = TABLE + "pilot"
        check(not (RESULTS / (TABLE + "board.csv")).exists())
        write(TABLE + "board", describe(settings))
        for k, r in (("", warm["cost"]), ("_checks", warm["checks"]), ("_device", [bill])):
            check(not (RESULTS / (name + k + ".csv")).exists())
            write(name + k, r)
        return
    check_seals("CEDAR-LIVE-PILOT")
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
