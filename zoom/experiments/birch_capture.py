"""Replay a common list with each frozen question-region reader, without grading."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.birch import BASE, METHODS, SHAPES, Count, suite
from src.data import CACHE, RESULTS
from src.grove import SOURCE
from src.guten import Shelf, check
from src.guten_joint import evaluate
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_capture import fingerprint
from .guten_data import catalog, inputs
from .guten_reveal import join
from .pool_capture import load as reference
from .reader_replay import records
from .sparse_capture import SHAPES as HEADS
from .sparse_capture import audit
from .veto_views import arrays, save

HOME = CACHE / "birch"


def paths(m):
    p = HOME / (m["book"] + "-capture.npz")
    return p, p.with_suffix(".json")


def tagged(k):
    return "reply_" + k if k in ("raw", "margin") else k


def check_data(data, prior, rows):
    check(set(data) == set(HEADS) and len(rows) == len(METHODS))
    plan = {k: v for k, v in prior.items() if k not in {tagged(t) for t in HEADS}}
    result = {}
    info = {r["mode"]: r for r in rows}
    for i, k in enumerate(METHODS):
        raw = {z: x[i] for z, x in data.items()}
        audit(raw, plan)
        charge = raw["reader_work"]
        check(np.array_equal(charge, prior["reader_work"]) and (charge[:, :, 1] == 1).all())
        check(info[k]["macs"] == SHAPES[k].work(charge[:, :, 0]).sum())
        check(
            info[k]["pairs"] == info[k]["calls"] == 960
            and info[k]["tokens"] == charge[:, :, 0].sum()
        )
        z = plan | {tagged(t): x for t, x in raw.items()}
        check(set(z) == set(prior))
        result[k] = z
    return result


def load(m, expected=None):
    f, g = paths(m)
    info = json.loads(g.read_bytes())
    summary = info["book"]
    old, x = reference(m)
    check(
        summary["book"] == m["book"]
        and m["input"] == summary["input"]
        and old["sha"] == summary["prior"]
    )
    check(f.stat().st_size == summary["bytes"] and digest(f) == summary["sha"])
    if expected is not None:
        check(expected["sha"] == summary["sha"] and expected["book"] == summary["book"])
    data = arrays(f)
    check(all(v.shape[:3] == (len(METHODS), 30, 32) for v in data.values()))
    return info, check_data(data, x[SOURCE], info["rows"])


def measure(m, source, nets, n):
    t = clock()
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    old, x = reference(m, source)
    prior = x[SOURCE]
    v = clock()
    output = {}
    rows = []
    offset = n % len(METHODS)
    order = METHODS[offset:] + METHODS[:offset]
    for slot, k in enumerate(order):
        proxy = Count(nets[k], SHAPES[k])
        a, bill = evaluate(proxy, shelf, book.questions, prior["ids"], "reader")
        price = proxy.usage(a["reader_work"], bill)
        check(np.array_equal(a["reader_work"], prior["reader_work"]))
        bill["split_count"] = bill.pop("split")
        rows.append(dict(book=m["book"], split=m["split"], mode=k, slot=slot, **bill, **price))
        output[k] = a
        print(m["book"], slot, k, bill["tokens"], round(bill["seconds"], 5), flush=True)
    data = join([output[k] for k in METHODS])
    got = check_data(data, prior, rows)
    summary = dict(
        book=m["book"],
        split=m["split"],
        input=m["input"],
        prior=old["sha"],
        load=v - t,
        shifts=int((got[BASE]["coords"][:, :, :2] != prior["coords"][:, :, :2]).any(2).sum()),
        margin=int((got[BASE]["reply_margin"] != prior["reply_margin"]).sum()),
        largest=float(np.max(np.abs(got[BASE]["reply_margin"] - prior["reply_margin"]))),
    )
    return dict(book=summary, rows=rows), data


def record(m, source, nets, n, identity):
    f, g = paths(m)
    if not g.exists():
        info, x = measure(m, source, nets, n)
        tmp = f.with_suffix(".stage")
        save(False, tmp, x)
        tmp.replace(f)
        info["book"].update(sha=digest(f), bytes=f.stat().st_size)
        info["identity"] = identity
        with g.open("x") as h:
            json.dump(info, h)
    info, _ = load(m)
    check(info["identity"] == identity and info["book"]["prior"] == source["sha"])
    check(
        all(
            r["slot"] == s and r["mode"] == METHODS[(n + s) % len(METHODS)]
            for s, r in enumerate(info["rows"])
        )
    )
    return info


def verify():
    check_seals(
        "BIRCH-CAPTURE",
        "BIRCH-CODE",
        "BIRCH-PILOT",
        "BIRCH-PLAN",
        "POOL-OBSERVATIONS",
        "POOL-LISTS",
        "SLIM",
        "SHORTCUT_SELECTED",
    )
    name = "birch_capture"
    models = records(name + "_models")
    check(models == records("birch_pilot_models") and [r["mode"] for r in models] == list(METHODS))
    for k, row in zip(METHODS, models, strict=True):
        check(all(int(row[h]) == v for h, v in vars(SHAPES[k]).items()))
        check(int(row["memory"]) == int(row["parameters"]) * 2)
        check(
            int(row["attention"]) == SHAPES[k].attention and int(row["linear"]) == SHAPES[k].linear
        )
        check(len(bytes.fromhex(row["source"])) == 32)
    info = records(name)
    work = records(name + "_work")
    earlier = records("pool_capture")
    check(len(info) == 100 and len(work) == 1300)
    for i, (m, r, a) in enumerate(zip(catalog(), info, earlier, strict=True)):
        check(
            r["book"] == a["book"] == m["book"]
            and r["input"] == m["input"]
            and a["sha"] == r["prior"]
        )
        check(
            r["split"] == m["split"]
            and 0 <= int(r["shifts"]) <= 960
            and 0 <= int(r["margin"]) <= 960
        )
        batch = set()
        lengths = set()
        for j, q in enumerate(work[i * 13 : i * 13 + 13]):
            k = METHODS[(i + j) % 13]
            check(q["mode"] == k and q["book"] == m["book"] and int(q["slot"]) == j)
            check(int(q["pairs"]) == int(q["calls"]) == 960 and int(q["split_count"]) == 0)
            check(
                int(q["padded"]) >= int(q["tokens"]) > 0 and int(q["issued"]) >= int(q["macs"]) > 0
            )
            check(
                abs(float(q["seconds"]) - sum(float(q[t]) for t in ("model", "other", "prepare")))
                < 1e-8
            )
            batch.add((q["tokens"], q["padded"], q["batches"], q["max_length"]))
            for cost, token in (("macs", "tokens"), ("issued", "padded")):
                n = int(q[cost]) - SHAPES[k].linear * int(q[token])
                sq, rem = divmod(n, SHAPES[k].attention)
                check(rem == 0 and 0 < sq <= 512 * int(q[token]))
                if cost == "macs":
                    u = sq
                else:
                    lengths.add((u, sq))
        check(len(batch) == len(lengths) == 1)
    print("verified", len(work), sum(int(r["pairs"]) for r in work))


def run(pilot):
    import mlx.core as mx

    check_seals(
        "BIRCH-PLAN",
        "BIRCH-CODE",
        "GUTEN-JOINT",
        "SLIM",
        "SHORTCUT_DEVICE",
        "SHORTCUT_SELECTED",
        "POOL-OBSERVATIONS",
        "POOL-LISTS",
        "POOL-CORE",
        "POOL-CAPTURE-CODE",
    )
    key = "birch_pilot" if pilot else "birch_capture"
    check(
        all(
            not (RESULTS / (key + t + ".csv")).exists() for t in ("", "_work", "_models", "_device")
        )
    )
    HOME.mkdir(exist_ok=True, parents=True)
    identity = fingerprint(["reader", "msmarco", "ettin"])
    check(identity == records("guten_device")[0]["models"])
    t = clock()
    nets, models = suite(records("shortcut_winners"))
    mx.synchronize()
    stats = dict(setup=clock() - t, models=identity)
    source = {r["book"]: r for r in records("pool_capture")}
    check(len(source) == 100 and len(nets) == 13)
    first = catalog("train")[0]
    t = clock()
    warm, _ = measure(first, source[first["book"]], nets, 0)
    stats["warm"] = clock() - t
    if pilot:
        info, work = [warm["book"]], warm["rows"]
    else:
        check_seals("BIRCH-PILOT")
        check(records("birch_pilot_models") == [{k: str(v) for k, v in r.items()} for r in models])
        info, work = [], []
        for n, m in enumerate(catalog()):
            v = record(m, source[m["book"]], nets, n, models)
            info.append(v["book"])
            work += v["rows"]
            print("written", len(info), m["book"], info[-1]["shifts"], flush=True)
    for s, b in (("", info), ("_work", work), ("_models", models), ("_device", [stats])):
        write(key + s, b)
    print("finished", len(work), stats)


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"], ["verify"]))
    if sys.argv[1] == "verify":
        verify()
    else:
        run(sys.argv[1] == "pilot")
