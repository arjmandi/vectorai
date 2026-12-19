"""Record shared computation, content features and held-back replies; never open grades here."""

import gc
import sys
import tempfile
from pathlib import Path
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.beacon import require, validate_paid, visible_only
from src.beacon_record import digest
from src.data import CACHE, squad
from src.nearby import Streams
from src.squadshifts import HOME, PANELS, Request
from src.squadshifts_device import FILES, capture, load, models, write_index
from src.velocity_store import check_seals

from .beacon_capture import collect
from .common import write
from .squadshifts_data import requests


def run(root, tag, r, nets, pilot=False):
    base = root / tag
    folder = base / "index"
    start = clock()
    t = write_index(folder, nets[0], nets[2], r.pages)
    mx.synchronize()
    written = clock()
    reader = load(folder, nets)
    require(list(reader.pages) == r.pages, "Different source corpus")
    mx.synchronize()
    restored = clock()
    q, paid, log = capture(reader, r.questions, tag)
    y = visible_only(q)
    validate_paid(y, paid)
    d = reader.docs
    ptr = np.r_[0, np.cumsum(q["question"])]
    Streams(q["token"], ptr, d.token, d.ptr, q["ids"]).verify(y, d.spans)
    require(
        q["ref"].shape == (len(r.questions), 384)
        and q["code"].shape == (ptr[-1], 384)
        and len(q["token"]) == ptr[-1]
        and len(q["ids"]) == len(r.questions)
        and np.isfinite(q["code"]).all()
        and np.isfinite(q["ref"]).all(),
        "Missing query features",
    )
    if pilot:
        earlier, raw, ids = collect(reader, r.questions)
        require(
            all(np.array_equal(earlier[k], v) for k, v in y.items())
            and np.array_equal(raw, paid)
            and np.array_equal(ids, q["ids"]),
            "Earlier implementation disagrees",
        )
    paths = (base / "unpaid.npz", base / "paid.npy")
    with paths[0].open("xb") as f:
        np.savez(f, **q)
    with paths[1].open("xb") as f:
        np.save(f, paid)
    inventory = dict(
        zip(
            ("index_sha", "token_sha", "terms_sha"),
            (digest(folder / k) for k in FILES),
            strict=True,
        )
    )
    stats = dict(
        panel=tag,
        **r.audit(),
        **log,
        storage=t,
        doc_tokens=len(d.token),
        write=written - start,
        reload=restored - written,
        **inventory,
        unpaid_sha=digest(paths[0]),
        paid_sha=digest(paths[1]),
        record_bytes=sum(a.stat().st_size for a in paths),
        repeated=paid.shape[0] * 8 if pilot else 0,
        total=clock() - start,
    )
    print("verified", tag, t, log["pairs"], round(stats["total"], 3), flush=True)
    return stats


def pilot(cpu):
    if cpu:
        mx.set_default_device(mx.cpu)
    nets = models(mx.float32 if cpu else mx.float16)
    data = squad("check")
    observed = Request(data.docs[:144], data.queries[: 13 if cpu else 128])
    with tempfile.TemporaryDirectory(dir=CACHE) as d:
        result = run(Path(d), "pilot", observed, nets, True)
        if not cpu:
            write("squadshifts_device_check", [result])


def main():
    check_seals(
        "SQUADSHIFTS-PLAN",
        "SQUADSHIFTS-INPUTS",
        "SQUADSHIFTS-PARITY",
        "SQUADSHIFTS-CAPTURE-CODE",
        "SQUADSHIFTS-PILOT",
    )
    nets = models()
    rows = []
    for panel in PANELS:
        f = HOME / (panel + "-capture.csv")
        if f.exists():
            from .reader_replay import records

            (row,) = records("squadshifts_device_" + panel)
            require(
                row["panel"] == panel
                and f.read_text().strip() == row["paid_sha"] == digest(HOME / panel / "paid.npy")
                and row["unpaid_sha"] == digest(HOME / panel / "unpaid.npz"),
                "Interrupted archive changed",
            )
        else:
            row = run(HOME, panel, requests(panel), nets)
            write("squadshifts_device_" + panel, [row])
            with f.open("x") as h:
                h.write(row["paid_sha"] + "\n")
        rows.append(row)
        gc.collect()
        mx.clear_cache()
    write("squadshifts_device", rows)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["pilot"], ["cpu"]), "Usage: [pilot|cpu]")
    if len(sys.argv) == 2:
        pilot(sys.argv[1] == "cpu")
    else:
        main()
