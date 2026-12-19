"""Measure addresses before accessing any answer labels. All encoded documents remain local."""

import json
import sys
import time

import numpy as np

from src.bearings import rank, weights
from src.compass import Reader, average
from src.compass_fit import full
from src.edge_data import digest
from src.shelves import read
from src.shelves_read import Lexicon, Reference

from .bearings_lists import validate_order
from .carriers_fit import open_table
from .shelves_fit import load_projection, location, store
from .shelves_plan import FOLDER, SOURCE, codes, selection

ALT = ("field", "maximum", "raw_tilt", "raw_max")


def controls(b):
    with np.load(SOURCE / f"scores-{b}.npz") as f:
        choices = {key: rank(f[key]) for key in ("bm", "dense", "late", "mixed")}
    with np.load(SOURCE / f"pred-local-{b}.npz") as f:
        order = np.lexsort((f["ids"], -f["score"]), axis=1)[:, :32]
        choices["trained"] = np.take_along_axis(f["ids"], order, axis=1)
    return choices


def records(shared, b):
    shapes, specs = selection()
    path = FOLDER / f"sealed-{b}.json"
    manifest = json.loads(path.read_bytes())
    if manifest["book"] != b or manifest["shared"] != shared.digest().hex():
        raise ValueError("Book or dictionary changed")
    by_name = {r["reader"]: r for r in manifest["records"]}
    if set(by_name) != set(specs[b]):
        raise ValueError("Missing selected packet")
    outputs, cache = {}, {}
    for k, item in sorted(specs[b].items()):
        entry = by_name[k]
        blob = location(b, item)
        key = entry["sha256"]
        if item.key != entry["candidate"] or digest(blob) != key:
            raise ValueError("Unrecognized table")
        if key not in cache:
            cache[key] = read(blob.read_bytes(), shared)
        packet = cache[key]
        width = 0 if item.fit == "raw" else shapes[b][item.bits]
        if packet.mode != item.mode or packet.bits != item.bits or packet.coef.shape[1] != width:
            raise ValueError("Wrong precision")
        outputs[k] = packet
    return outputs


def question(b):
    if not (FOLDER / f"sealed-{b}.json").exists():
        raise ValueError("No frozen record")
    path = FOLDER / f"ask-{b}.npz"
    item = json.loads((FOLDER / f"questions-{b}.json").read_bytes())
    if (
        item["book"] != b
        or digest(path) != item["sha256"]
        or item["source"] != digest(SOURCE / f"source-{b}.json")
    ):
        raise ValueError("Altered question panel")
    with np.load(path, allow_pickle=False) as f:
        return f["v"], f["ids"], f["ptr"]


def main(b):
    start = time.perf_counter()
    shared = open_table("average")
    v, meta = load_projection(b)
    ids, ptr = codes(b)
    packets = records(shared, b)
    u, codes_q, ptr_q = question(b)
    n, m = len(ptr_q) - 1, len(ptr) - 1
    w = weights(ids, ptr, codes_q)
    events = []

    def tick(name, t):
        elapsed = time.perf_counter() - t
        events.append(dict(book=b, event=name, n=n, m=m, seconds=elapsed))
        print(b, name, round(elapsed, 3), flush=True)

    def valid(order, measures, key):
        validate_order(order, n, m)
        if measures is not None and (measures.shape != (n, 9) or not np.isfinite(measures).all()):
            raise ArithmeticError("Changed metrics")
        if key in data:
            raise ValueError("Repeated choice")
        data[key] = order.astype("<u2")
        if measures is not None:
            data["metric_" + key] = measures

    lex = Lexicon(shared, packets["field"])
    np.testing.assert_array_equal(packets["field"].idf(codes_q), w)
    np.testing.assert_array_equal(packets["field"].ids, ids)
    np.testing.assert_array_equal(packets["field"].ptr, ptr)
    tick("load", start)
    t = time.perf_counter()
    y = average(full(v, ptr, u), ptr_q, w)
    truth = Reference(y)
    data = {}
    valid(*truth.metrics(y), "reference")
    tick("reference", t)
    parity = []
    for prefix, z in (("", u), ("static_", shared.table[codes_q])):
        for mode, primary in (("tilt", "field"), ("max", "maximum")):
            t = time.perf_counter()
            terms, mean = lex.kernel(z, codes_q, ptr_q, mode)
            tick(prefix + mode, t)
            t = time.perf_counter()
            for name, p in packets.items():
                if p.mode != mode or (prefix and name not in ALT):
                    continue
                reply = lex.scores(p, terms, mean)
                valid(*truth.metrics(reply), prefix + name)
                if name == primary:
                    # Independent call through the original deployment path for three questions.
                    upto = min(3, n)
                    count = ptr_q[upto]
                    actual = Reader(shared, p).score(
                        z[:count], codes_q[:count], ptr_q[: upto + 1], block=7
                    )
                    error = float(np.max(np.abs(actual - reply[:upto])))
                    mismatch = int((rank(actual) != rank(reply[:upto])).any(axis=1).sum())
                    if error > 1e-10:
                        raise ArithmeticError("Reading path mismatch")
                    parity.append(
                        dict(book=b, reader=prefix + name, rows=upto, error=error, changed=mismatch)
                    )
            tick(prefix + mode + "_options", t)
            del terms
    t = time.perf_counter()
    for k, order in controls(b).items():
        valid(order, None, k)
    tick("controls", t)
    if len(data) != 31:
        raise ValueError("Unexpected number of readouts")
    stage = FOLDER / f"orders-{b}.stage.npz"
    p = FOLDER / f"orders-{b}.npz"
    np.savez_compressed(stage, **data)
    stage.replace(p)
    tick("total", start)
    store(
        FOLDER / f"read-{b}.json",
        dict(
            book=b,
            v=meta["sha256"],
            choices=digest(p),
            events=events,
            parity=parity,
            record=digest(FOLDER / f"sealed-{b}.json"),
            direct=digest(SOURCE / f"scores-{b}.npz"),
            trained=digest(SOURCE / f"pred-local-{b}.npz"),
        ),
    )
    print("read", b, meta["source_bytes"], len(data), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
