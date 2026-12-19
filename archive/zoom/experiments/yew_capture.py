"""Record development actions. Public output contains counts, timings and fingerprints."""

import sys
import tempfile
from pathlib import Path
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src import fir_device as device
from src import squadshifts_device as base
from src.data import squad
from src.fir import MODES, WRITERS, select
from src.gather import Map
from src.net import Net
from src.pine_data import receipt
from src.pine_reader import restore
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals
from src.yew import HOME, METHODS, SPLITS, Work, memory, ordered, price
from src.yew_reader import Offers, evaluate

from .common import write
from .maple_check import model
from .queue_live_run import text_fingerprint


def inputs(k):
    pilot = k == "pilot"
    split = "tune" if pilot else k
    data = squad(split)
    ix = ordered(split, data.ids, data.queries)
    if pilot:
        ix = ix[:17]
    return data.docs, [data.queries[i] for i in ix]


def stages():
    verified = select(receipt("fir_write"), WRITERS, "writer") + select(
        receipt("fir_prepare"), MODES, "reader"
    )
    check([{k: str(v) for k, v in row.items()} for row in verified] == receipt("fir_choice"))
    return [r["method"] for r in verified if r["chosen"]]


def seal(path, x):
    if path.exists():
        with np.load(path) as old:
            check(set(old.files) == set(x) and all(np.array_equal(old[k], v) for k, v in x.items()))
    else:
        tmp = path.with_suffix(".temporary.npz")
        np.savez(tmp, **x)
        tmp.replace(path)
    return dict(bytes=path.stat().st_size, sha256=digest(path))


def execution(stage, docs, asks, folder, private):
    writer, reader = stages()
    standard = base.models()
    adapted = Net("reader")
    restore(adapted, False)
    forecast = model()
    nets = (standard[1], adapted)
    active, secondary, setup = device.create(folder / "index", standard, docs, writer)
    t = clock()
    state = device.run(active, secondary, asks, Map(), reader)
    mx.synchronize()
    prepare = clock() - t
    addr = state.search.ids
    origin = memory(state, active.docs, secondary)
    i, j = np.indices(addr.shape).reshape(2, -1)
    w = Work.make(origin, addr, i, j)
    start = clock()
    values = Offers.make(w, forecast)
    prediction = clock() - start
    archive = state.arrays()
    archive.update(
        page_ptr=origin.dp,
        page_token=origin.token,
        page_span=active.docs.spans,
        doc_code=origin.doc,
        ptr=values.ptr,
        pred=values.pred,
    )
    stored = seal(private / "input.npz", archive)
    ledger = dict(
        stage=stage,
        n=len(asks),
        docs=len(docs),
        pairs=len(w.ask),
        writer=writer,
        reader=reader,
        search=prepare,
        setup=setup["setup"],
        index_bytes=setup["index_bytes"],
        forecast=prediction,
        positions=len(values.pred),
        question_hash=text_fingerprint(asks),
        doc_hash=text_fingerprint(docs),
        **stored,
    )
    print("prepared", ledger, flush=True)
    reference = base.read(
        standard[1], active.docs, active.pages, [state.search.text[k] for k in i], w.page, w.rank
    )
    rows = []
    for a, (method, rate) in enumerate(METHODS):
        out = evaluate(w, nets, values, active.docs.spans, active.pages, method, rate, archive=True)
        out.audit(w, method, rate)
        if a == 0:
            check(np.array_equal(reference, out.raw))
        stored = seal(
            private / f"read{a}.npz",
            dict(
                answer=out.guess,
                cost=out.charged,
                raw=out.raw,
                active=out.active,
                points=out.points(),
            ),
        )
        row = dict(
            stage=stage,
            index=a,
            method=method,
            rate=rate,
            pairs=len(reference),
            **price(out.charged),
            elapsed=out.elapsed,
            schedule=out.planning,
            receive=out.decoding,
            same=int((out.raw[:, :2] == reference[:, :2]).all(1).sum()),
            **stored,
        )
        rows.append(row)
        print(
            stage,
            a,
            method,
            rate,
            len(reference),
            row["same"],
            round(row["elapsed"], 4),
            flush=True,
        )
    write(f"yew_{stage}_inputs", [ledger])
    write(f"yew_{stage}_readers", rows)


def run(phase):
    check(phase in ("pilot", *SPLITS))
    check_seals(
        "ASH-PLAN",
        "YEW-PLAN",
        "YEW-CORE",
        "YEW-DEVICE",
        "YEW-CAPTURE-CODE",
        "PINE-FIT",
        "PINE-READ",
        "PINE-REPORT",
        "PINE-READER",
        "MAPLE-FIT",
        "MAPLE-CORE",
        "MAPLE-DATA",
        "MAPLE-CHECK-CODE",
        "FIR-TIME",
        "FIR-DEVICE",
        "FIR-CORE",
        "QUEUE-LIVE-CODE",
    )
    if phase != "pilot":
        check_seals("YEW-PILOT")
    private = HOME / phase
    private.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HOME, prefix="index-") as home:
        execution(phase, *inputs(phase), Path(home), private)


if __name__ == "__main__":
    run(sys.argv[1])
