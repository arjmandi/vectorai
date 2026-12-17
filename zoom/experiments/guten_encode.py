"""Immutable per-book BGE matrices and a separate accounting of every model input."""

import hashlib
import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, RESULTS
from src.fable_encoder import Engine
from src.guten import Shelf
from src.guten_encoder import encode
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import ROOT, catalog, inputs, require

KINDS = ("passage", "child", "question")


def paths(idx):
    base = ROOT / f"{int(idx)}-bge"
    return base.with_suffix(".npz"), base.with_suffix(".json")


def load(meta, model=None):
    f, path = paths(meta["book"])
    row = json.loads(path.read_bytes())
    require(row["book"] == meta["book"] and row["split"] == meta["split"])
    require(row["input"] == meta["input"] and digest(f) == row["sha"])
    require(model is None or row["model"] == model)
    with np.load(f) as z:
        require(set(z.files) == set(KINDS))
        vec = {k: z[k] for k in KINDS}
    require(
        row["passage_count"] == int(meta["passages"])
        and row["question_count"] == int(meta["questions"])
    )
    for k, x in vec.items():
        require(x.shape == (int(row[k + "_count"]), 384) and x.dtype == np.float16)
        require(
            x.nbytes == row[k + "_bytes"]
            and np.all(np.abs(np.linalg.norm(x.astype("f"), axis=1) - 1) < 0.001)
        )
    return row, vec


def measure(engine, book):
    t = clock()
    shelf = Shelf.build(book.chunks)
    local = [shelf.local(i) for i in range(len(shelf.lo))]
    info = dict(layout=clock() - t)
    vectors = {}
    for k, texts in zip(KINDS, (book.chunks, local, book.questions), strict=True):
        vectors[k], stats = encode(engine, texts, k == "question")
        info.update({k + "_" + s: v for s, v in stats.items()})
    return vectors, info


def main(trial=False):
    check_seals("GUTEN-PLAN", "GUTEN-DATA", "GUTEN-READ", "GUTEN-ENCODER")
    start = clock()
    net = Engine(CACHE / "bge", False)
    model = hashlib.sha256(json.dumps(net.files, sort_keys=True).encode()).hexdigest()
    print("BGE", model, round(clock() - start, 2))
    require(trial or not (RESULTS / "guten_bge.csv").exists())
    logs = []
    for meta in catalog():
        i = meta["book"]
        f, receipt = paths(i)
        if trial or not receipt.exists():
            if not trial and (ROOT / "hold").exists():
                print("Held before book", i)
                return 3
            book = inputs(meta)
            if trial:
                book.chunks = book.chunks[:12]
                book.questions = book.questions[:4]
            t = clock()
            vec, info = measure(net, book)
            if trial:
                print(info)
                return 0
            info = dict(
                book=i,
                split=meta["split"],
                input=meta["input"],
                model=model,
                **info,
                seconds=clock() - t,
            )
            np.savez(f, **vec)
            info.update(sha=digest(f), bytes=f.stat().st_size)
            receipt.write_text(json.dumps(info) + "\n")
            del vec, book
        row, bank = load(meta, model)
        del bank
        logs.append(row)
        print(
            row["split"],
            i,
            len(logs),
            row["passage_pieces"],
            row["child_pieces"],
            round(row["seconds"], 3),
            round(clock() - start, 2),
            flush=True,
        )
    require(len(logs) == 100)
    write("guten_bge", logs)
    return 0


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["trial"]))
    sys.exit(main(len(sys.argv) > 1))
