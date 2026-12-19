"""Capture the union of five immutable lists, without loading any labels."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.guten import Shelf, check
from src.guten_joint import evaluate
from src.sparse_rank import METHODS
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_capture import fingerprint
from .guten_data import catalog, inputs
from .reader_replay import records
from .sparse_lists import load as candidates
from .sparse_write import HOME

SHAPES = dict(raw=(), margin=(), coords=(8,), starts=(8, 3), other=(28,), reader_work=(2,))


def audit(data, plan):
    size = plan["ids"].shape
    check(
        all(data[k].shape == (*size, *s) and np.isfinite(data[k]).all() for k, s in SHAPES.items())
    )
    left, right, a, b, x, y, n, length = np.moveaxis(data["coords"], 2, 0)
    check(
        ((plan["lo"] <= left) & (left < right) & (right <= plan["hi"]) & (0 <= a) & (a < b)).all()
    )
    check(((0 <= x) & (x < y) & (y <= n) & (n < length)).all())
    mass = data["starts"][:, :, :, 2]
    check((mass >= 0).all() and (mass.sum(-1) <= 1.00001).all() and (mass.sum(-1) > 0).all())
    check((data["reader_work"] > 0).all())
    t = data["other"]
    check(np.allclose(data["margin"], t[:, :, 0] + t[:, :, 1] - t[:, :, 2], atol=2e-5))


def separate(plans, reverse, data):
    check(tuple(plans) == METHODS and set(data) == set(SHAPES))
    check(reverse.shape == (len(plans["product"]["ids"]), len(METHODS), 32))
    check(0 == reverse.min() and reverse.max() + 1 == len(data["coords"]))
    for h, k in enumerate(METHODS):
        raw = {s: x[reverse[:, h]] for s, x in data.items()}
        audit(raw, plans[k])
        result = plans[k] | {
            ("reply_" + s if s in ("raw", "margin") else s): x for s, x in raw.items()
        }
        yield k, result


def paths(m):
    p = HOME / (m["book"] + "-capture.npz")
    return p, p.with_suffix(".json")


def load(m, expected=None):
    f, receipt = paths(m)
    info = json.loads(receipt.read_bytes())
    original, _, plans, (rows, idx, reverse) = candidates(m)
    check(
        info["input"] == m["input"]
        and info["book"] == m["book"]
        and info["lists"] == original["sha"]
    )
    check(info["sha"] == digest(f) and info["size"] == f.stat().st_size)
    if expected is not None:
        check(
            expected["sha"] == info["sha"]
            and expected["book"] == info["book"]
            and expected["weights"] == info["weights"]
        )
    with np.load(f, allow_pickle=False) as g:
        raw = dict(g)
    n = len(rows)
    check(info["pairs"] == n == len(idx))
    check(all(raw[k].shape == (n, *s) for k, s in SHAPES.items()))
    check(np.array_equal(raw["reader_work"].sum(0), [info["tokens"], info["calls"]]))
    return info, dict(separate(plans, reverse, raw))


def measure(m, source, net, model, pilot=False):
    f, receipt = paths(m)
    if pilot or not receipt.exists():
        t = clock()
        book = inputs(m)
        shelf = Shelf.build(book.chunks)
        original, _, plans, (row, idx, reverse) = candidates(m, source)
        v = clock()
        raw, cost = evaluate(net, shelf, [book.questions[r] for r in row], idx[:, None], "reader")
        data = {k: x[:, 0] for k, x in raw.items()}
        check(cost["pairs"] == original["pairs"] == len(row))
        for _, plan in separate(plans, reverse, data):
            check(len(plan["ids"]) == 30)
        coords = data["coords"]
        first, last, a, b = coords[:, :4].T
        check((shelf.begin[first] <= a).all() and (shelf.end[last - 1] >= b).all())
        info = dict(
            book=m["book"],
            partition=m["split"],
            input=m["input"],
            lists=original["sha"],
            weights=model,
            load=v - t,
            **cost,
        )
        if pilot:
            return info
        tmp = f.with_suffix(".writing")
        with tmp.open("xb") as h:
            np.savez_compressed(h, **data)
        tmp.replace(f)
        info.update(sha=digest(f), size=f.stat().st_size)
        with receipt.open("x") as h:
            json.dump(info, h)
    info, _ = load(m)
    check(info["lists"] == source["sha"] and info["weights"] == model)
    return info


def main(pilot):
    import mlx.core as mx

    from src.net import Net

    check_seals(
        "SPARSE-LISTS",
        "SPARSE-LISTS-CODE",
        "SPARSE-CAPTURE-CODE",
        "SPARSE-CORE",
        "SPARSE-PLAN",
        "GUTEN-JOINT",
        "GUTEN-OBSERVATIONS",
        "SPARSE-WRITE-CODE",
    )
    key = "sparse_capture_pilot" if pilot else "sparse_capture"
    check(not (RESULTS / (key + ".csv")).exists())
    identity = fingerprint(["reader", "msmarco", "ettin"])
    check(identity == records("guten_device")[0]["models"])
    model = fingerprint(["reader"])
    t = clock()
    net = Net("reader", mx.float16)
    mx.synchronize()
    setup = clock() - t
    refs = records("sparse_lists")
    if pilot:
        info = measure(catalog("train")[0], refs[0], net, model, True)
        print(info)
        write(key, [info])
        return
    check_seals("SPARSE-CAPTURE-PILOT")
    start = clock()
    rows = []
    for m, source in zip(catalog(), refs, strict=True):
        info = measure(m, source, net, model)
        rows.append(info)
        print(
            len(rows),
            m["book"],
            m["split"],
            info["pairs"],
            info["tokens"],
            round(info["seconds"], 3),
            round(clock() - start, 1),
            flush=True,
        )
    check(len(rows) == 100)
    write(key, rows)
    write(key + "_device", [dict(model=model, identity=identity, seconds=setup, books=len(rows))])
    print("work", *[sum(r[k] for r in rows) for k in ("pairs", "tokens", "seconds", "size")])


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"]))
    main(sys.argv[1] == "pilot")
