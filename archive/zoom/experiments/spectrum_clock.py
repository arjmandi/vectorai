"""Issue all methods from raw questions. The paid audit always runs first."""

import json
import resource
import sys
import time
from types import SimpleNamespace

import numpy as np
from catboost import CatBoostClassifier

from src.coincidence import positional
from src.coincident_reader import PositionBook
from src.coincident_text import Words, expanded
from src.corroborate import stem
from src.data import OUT
from src.edge_data import digest
from src.last_service import WARM
from src.library_search import MiniBook
from src.river_service import Reader as Earlier
from src.river_service import compile_tree
from src.source_query import heat_dict
from src.spectrum_audit import PRIMARY, RULES, SAMPLE, audit_threshold, rank
from src.spectrum_live import CLOCKS, COLS, MENU, QUEUE, WORKS, Reader, schedule, trial
from src.spectrum_reader import CUT, Book
from src.static_tables import Table
from src.vertex_data import text, titles
from src.vertex_study import verify

from .common import write
from .spectrum_fit import DICT, HOME, ROOTS, inputs, read, restore

tick = time.perf_counter_ns


def previous(docs, tables, native):
    """Same construction, features and hot service as the previous direct controls."""
    start = tick()
    base = MiniBook.build(docs, {})
    base.bank["sse"] = tables["sse"].encode(docs)
    table = expanded(tables["shimmer"], docs)
    f = heat_dict(base.bank["sse"])
    plain = PositionBook(base, table=table, filters=f)
    middle = tick()
    bank = Words.compile(base, docs)
    plain.positional = positional(bank)
    end = tick()

    def storage(x):
        return sum(a.nbytes for a in (x.indptr, x.indices, x.data))

    first = (
        sum(storage(x) for x in base.saved.values())
        + sum(len(k.encode()) + 4 for idx in base.vocab for k in idx)
        + base.words.nbytes
        + base.bank["sse"].nbytes
        + storage(table)
        + f.nbytes
    )
    info = dict(
        old_base=(middle - start) * 1.0e-9,
        old_pairs=(end - middle) * 1.0e-9,
        old_bytes=first,
        old_pair_bytes=bank.idx.nbytes + bank.ptr.nbytes + bank.weights.nbytes,
    )
    dummy = SimpleNamespace(book=SimpleNamespace(raw=docs))
    return Earlier(dummy, plain, None, tables, {}, native), info


def path(split):
    if split not in ("pilot", "test"):
        raise ValueError("Check phase")
    return HOME / (split + "-calls.npz")


def setup():
    base = {}
    hardware = {}
    for k in ROOTS:
        start = tick()
        base[k] = Table(DICT / k, k)
        hardware["load_" + k] = (tick() - start) * 1.0e-9
        hardware["bytes_" + k] = sum(a.nbytes for a in base[k].layers.values())
        hardware["tokenizer_" + k] = (DICT / k / "tokenizer.json").stat().st_size
    old = ("pairs", "direct")
    # Verify new weights once before charging model-specific activation.
    for k, tree in restore().items():
        if tree.tree_count_ != 210:
            raise ValueError("Incomplete fit " + k)
    previous = {}
    current = {}
    for label, models in (
        ("old_", {k: OUT / "coincidence" / ("combined_" + k + ".cbm") for k in old}),
        (
            "new_",
            {r["name"]: OUT / "spectrum" / (r["name"] + ".cbm") for r in read("spectrum_fits")},
        ),
    ):
        for k, file in models.items():
            start = tick()
            model = CatBoostClassifier().load_model(str(file))
            native = compile_tree(model)
            end = tick()
            (previous if label == "old_" else current)[k] = native
            hardware[label + k + "_load"] = (end - start) * 1.0e-9
            hardware[label + k + "_active"] = native.bytes
            hardware[label + k + "_bytes"] = file.stat().st_size
    return base, current, previous, hardware


def transfer():
    result = {
        "transfer_" + x["scheme"]: float(x["threshold"])
        for x in read("spectrum_thresholds")
        if x["rule"] == PRIMARY
    }
    if tuple(result) != WORKS or any(np.isnan(k) for k in result.values()):
        raise ValueError("Missing validation levels")
    return result


def build(group):
    readers = {}
    requests = []
    costs = []
    t, models, old, hardware = setup()
    # Load the common stemmer before either writer and reset word caches for fairness.
    stem("bringing")
    for b in group:
        x = json.loads(text(b).read_bytes())
        docs = x["docs"]
        stem.cache_clear()
        if b % 2:
            earlier, cost = previous(docs, t, old)
            stem.cache_clear()
            book, info = Book.write(docs, t)
        else:
            book, info = Book.write(docs, t)
            stem.cache_clear()
            earlier, cost = previous(docs, t, old)
        reader = Reader(book, docs, models, earlier)
        readers[b] = reader
        costs.append(dict(book=b, n=len(x["questions"]), source=digest(text(b)), **info, **cost))
        requests.extend((b, s) for s in x["questions"])
        print("prepared", b, len(docs), len(requests), flush=True)
    hardware["build_peak_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
        1 if sys.platform == "darwin" else 1024
    )
    for reader in readers.values():
        for k in MENU:
            reply = reader.reply(WARM, k, 0.0)
            reply.audit(reader.docs)
    return readers, requests, costs, hardware


def request_loop(readers, requests, transferred):
    books = np.array([b for b, _ in requests])
    before = tick()
    draws, paid = trial(books)
    sample_ns = tick() - before
    if paid.all() or not paid.any():
        raise ValueError("Need both audited and unaudited requests")
    n, m = len(requests), len(MENU)
    keys = np.full((2, n, m, CUT), 65535, "<u2")
    clocks = np.full((2, n, m, len(COLS)), -1, "i8")
    limits = np.full((2, len(QUEUE)), np.nan, "d")
    values = np.full((2, n, len(QUEUE)), np.nan, "d")
    charge = np.zeros((2, len(QUEUE)), "i8")
    current = transferred.copy()
    last_phase = None
    for r, phase, i, j, pos in schedule(paid, m):
        if last_phase != (r, phase):
            print("pass", r, "part", phase, flush=True)
            last_phase = r, phase
            current = transferred.copy()
            if phase:
                for u, name in enumerate(QUEUE):
                    start = tick()
                    threshold = audit_threshold(values[r, draws, u])
                    end = tick()
                    current[name] = threshold
                    limits[r, u] = threshold
                    charge[r, u] = sample_ns + (end - start)
        b, s = requests[i]
        reader = readers[b]
        k = MENU[j]
        reply = reader.reply(s, k, current.get(k))
        reply.audit(reader.docs)
        keys[r, i, j] = reply.keys
        clocks[r, i, j] = [*reply.clock, *reply.charges, pos]
        if k in QUEUE and phase == 0:
            values[r, i, QUEUE.index(k)] = reply.calibration
        elif reply.calibration is not None:
            raise ArithmeticError("Unexpected audit")
    np.testing.assert_array_equal(keys[0], keys[1])
    np.testing.assert_array_equal(
        clocks[0, ..., len(CLOCKS) : -1], clocks[1, ..., len(CLOCKS) : -1]
    )
    np.testing.assert_array_equal(limits[0], limits[1])
    np.testing.assert_array_equal(values[0], values[1])
    if (
        keys.max() == 65535
        or clocks.min() < 0
        or np.isnan(limits).any()
        or charge.min() <= 0
        or np.isnan(values[:, paid]).any()
        or not np.isnan(values[:, ~paid]).all()
    ):
        raise ArithmeticError("Incomplete or leaked receipt")
    return dict(
        books=books,
        keys=keys[0],
        clocks=clocks,
        limits=limits,
        charge=charge,
        draws=draws,
        paid=paid,
        values=values[0],
        names=MENU,
        columns=COLS,
    )


def main(split):
    target = path(split)
    inputs("val" if split == "pilot" else split)
    for name in (
        "SPECTRUM-CALIBRATION",
        "SPECTRUM-THRESHOLDS",
        "SPECTRUM-SERVICE",
        "COINCIDENCE_PARAMETERS",
    ):
        verify(name + ".sha256")
    if split == "test":
        for tag in ("PILOT", "GRADE"):
            verify("SPECTRUM-" + tag + ".sha256")
    readers, req, costs, hw = build((16, 17) if split == "pilot" else titles("test"))
    start = time.perf_counter()
    a = request_loop(readers, req, transfer())
    end = time.perf_counter()
    tmp = target.with_suffix(".stage.npz")
    np.savez_compressed(tmp, **a)
    tmp.replace(target)
    pre = "spectrum_" + split + "_"
    write(pre + "creation", costs)
    write(pre + "hardware", [hw])
    write(
        pre + "calls",
        [
            dict(
                n=len(req),
                editions=len(costs),
                methods=len(MENU),
                passes=2,
                calls=2 * len(req) * len(MENU),
                actual=(a["clocks"][..., 0].sum() + a["charge"].sum()) * 1e-9,
                elapsed=end - start,
                sha256=digest(target),
            )
        ],
    )
    write(
        pre + "audit",
        [
            dict(
                rule=k,
                draws=SAMPLE,
                unique=a["paid"].sum(),
                order=rank(),
                threshold=a["limits"][0, j],
                pass1_ns=a["charge"][0, j],
                pass2_ns=a["charge"][1, j],
            )
            for j, k in enumerate(RULES)
        ],
    )
    print("verified", split, len(req), 2 * len(req) * len(MENU), round(end - start, 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
