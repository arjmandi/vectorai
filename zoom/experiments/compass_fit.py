"""Seal the selected portable records before querying. Do not copy their token streams out."""

import json
import sys
import time

import numpy as np

from src.bearings_bank import address_path, read_doc, source_ptr
from src.compass import CAP, Packet, Shared
from src.compass_fit import learn
from src.compass_study import FOLDER, TITLE, calibration, fit, inputs, probes
from src.data import ROOT
from src.edge_data import digest
from src.rays_data import VOLUMES
from src.tangent_data import BOOKS, PREVIOUS

from .common import write


def first():
    FOLDER.mkdir(parents=True, exist_ok=True)
    vocab = PREVIOUS / "tmp" / "vocab.npy"
    t = time.perf_counter()
    shared, counts = learn(np.load(vocab, mmap_mode="r"), [calibration(k) for k in TITLE])
    path = FOLDER / "shared.npz"
    shared.save(path)
    blob = Shared.load(path)
    if blob.digest() != shared.digest():
        raise ValueError("Shared dictionary failed to round trip")
    seconds = time.perf_counter() - t
    files = [vocab, *[inputs(b, c) for b in TITLE for c in ("ids", "v")], path]
    rows = [
        dict(name=str(p.relative_to(ROOT.parent)), bytes=p.stat().st_size, sha256=digest(p))
        for p in files
    ]
    write("compass_sources", rows)
    meta = dict(
        types=len(counts),
        observed=int((counts > 0).sum()),
        positions=int(counts.sum()),
        shared_bytes=path.stat().st_size,
        dictionary=shared.table.nbytes,
        basis=shared.query.nbytes + shared.dual.nbytes,
        seconds=seconds,
        identity=shared.digest().hex(),
    )
    write("compass_global", [meta])
    print("shared", meta, flush=True)


def volume(name, shared, q):
    vals = read_doc(name, "v")
    ids = read_doc(name, "ids")
    cuts = source_ptr(name)
    start = time.perf_counter()
    clock = {}
    last = [start]

    def tick(key):
        end = time.perf_counter()
        clock[key] = end - last[0]
        last[0] = end
        print(name, key, round(clock[key], 3), flush=True)

    run = fit(shared, q, vals, ids, cuts, tick=tick)
    if len(run.rows) != 71 or len({r["candidate"] for r in run.rows}) != 71:
        raise ValueError("Incomplete search")
    elected = []
    seen = set()
    for arm, (_, row, blob) in sorted(run.chosen.items()):
        key = row["candidate"]
        path = FOLDER / f"{name}-{key}.vzc"
        if key not in seen:
            path.write_bytes(blob)
            seen.add(key)
            memory = Packet.read(path.read_bytes(), shared, shared.digest())
            if len(memory.coef) != len(cuts) - 1 or path.stat().st_size > CAP:
                raise ValueError("Broken record")
        elected.append(dict(reader=arm, **row, sha256=digest(path)))
    tick("store")
    summary = dict(
        positions=len(vals),
        passages=len(cuts) - 1,
        **clock,
        total=time.perf_counter() - start,
        kept=len(seen),
        examined=len(run.rows),
        teacher=digest(address_path(name, "v")),
        wordpieces=digest(address_path(name, "ids")),
    )
    out = dict(choices=elected, menu=run.rows, book=summary)
    stage = FOLDER / f"{name}-fit.stage"
    stage.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    stage.replace(FOLDER / f"{name}-fit.json")
    print(
        "selected",
        name,
        [
            (r["reader"], r["candidate"], round(r["error"], 4), round(r["overlap"], 4))
            for r in elected
            if r["reader"] in ("field", "other", "vector")
        ],
        flush=True,
    )


def run(split):
    if split not in ("dev", "test"):
        raise ValueError("Invalid preparation")
    shared = Shared.load(FOLDER / "shared.npz")
    q = probes()
    roster = BOOKS if split == "dev" else VOLUMES
    tables = {key: [] for key in ("menu", "choices", "book")}
    for b in roster:
        volume(b, shared, q)
        saved = json.loads((FOLDER / f"{b}-fit.json").read_text())
        for key in ("menu", "choices"):
            tables[key].extend(dict(book=b, **r) for r in saved[key])
        tables["book"].append(dict(book=b, **saved["book"]))
    for tag, table in tables.items():
        write(f"compass_{tag}_{split}", table)


if __name__ == "__main__":
    if sys.argv[1] == "shared":
        first()
    else:
        run(sys.argv[1])
