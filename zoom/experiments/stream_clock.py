"""Time an individual full query with equal access to the resident source and model."""

import csv
import json
import sys
import time

import numpy as np

from src.compass import Packet
from src.data import RESULTS
from src.edge_data import digest
from src.native import extension
from src.rays_data import VOLUMES
from src.shelves import read
from src.stream_read import ARMS, WARM, Lexical, Memory, Questions, schedule
from src.tangent_data import PREVIOUS

from .carriers_fit import open_table
from .common import write
from .shelves_plan import FOLDER, SOURCE, TITLES
from .widths_fit import FOLDER as SHORT

SPLITS = {"pilot": VOLUMES, "long": TITLES}


def packet_info(book):
    if book in VOLUMES:
        table = "widths_ready"
        folder, kind = SHORT, "vzc"
    elif book in TITLES:
        table = "shelves_records"
        folder, kind = FOLDER, "vzs"
    else:
        raise ValueError("Unexpected book")
    with (RESULTS / f"{table}.csv").open() as f:
        choices = [
            r for r in csv.DictReader(f) if int(r["book"]) == book and r["reader"] == "field"
        ]
    (row,) = choices
    return folder / f"{book}-{row['candidate']}.{kind}", row["sha256"]


def load(shared, book):
    file, check = packet_info(book)
    stamp = time.perf_counter()
    if digest(file) != check:
        raise ValueError("Invalid deployment")
    blob = file.read_bytes()
    p = Packet.read(blob, shared) if book in VOLUMES else read(blob, shared)
    read_time = time.perf_counter() - stamp
    stamp = time.perf_counter()
    memory = Memory(shared, p)
    setup = time.perf_counter() - stamp
    return memory, dict(record=len(blob), read=read_time, prepare=setup, **memory.footprint())


def study(shared, questions, b, short):
    obj = json.loads((SOURCE / f"source-{b}.json").read_bytes())
    texts = obj["questions"][:6] if short else obj["questions"]
    m, setup = load(shared, b)
    if len(obj["docs"]) != setup["passages"]:
        raise ValueError("Changed source")
    stamp = time.perf_counter()
    bm = Lexical(obj["docs"])
    setup["bm_time"] = time.perf_counter() - stamp
    csr = bm.matrix
    setup["bm_arrays"] = sum(x.nbytes for x in (csr.data, csr.indices, csr.indptr, bm.length))
    setup["bm_types"] = len(bm.vocab)
    for mode, method in ARMS:
        if mode == "bm":
            bm.serve(WARM)
        else:
            m.serve(questions, WARM, mode, method)
    timing = []
    result = {}
    for t, i, arms in schedule(len(texts), b):
        for j, (mode, method) in enumerate(arms):
            x = bm.serve(texts[i]) if mode == "bm" else m.serve(questions, texts[i], mode, method)
            timing.append(
                dict(book=b, index=i, trial=t, input=mode, method=method, position=j, **x.times())
            )
            if (i, mode) in result:
                result[i, mode].match(x)
            else:
                result[i, mode] = x
    rows = {
        f"{b}_{mode}": np.stack([result[i, mode].ids for i in range(len(texts))]).astype("<u2")
        for mode in ("context", "static", "bm")
    }
    return dict(book=b, n=len(texts), **setup), timing, rows


def required():
    with (RESULTS / "stream_pick.csv").open() as f:
        picked = [r["method"] for r in csv.DictReader(f)]
    if picked != ["block08", "mean_take8"]:
        raise ValueError("Check the two fixed selections")


def main(panel):
    required()
    extension("stream")
    import torch
    import transformers

    torch.set_num_threads(1)
    if torch.get_num_threads() != 1:
        raise ValueError("Single-thread experiment")
    path = PREVIOUS / "tmp" / "minilm"
    t = time.perf_counter()
    q = Questions(path)
    token_time = time.perf_counter() - t
    t = time.perf_counter()
    size = q.load()
    model_time = time.perf_counter() - t
    t = time.perf_counter()
    shared = open_table("average")
    table_time = time.perf_counter() - t
    inputs = dict(
        tokens=token_time,
        model=model_time,
        parameters=size,
        shared=table_time,
        shared_bytes=sum(x.nbytes for x in (shared.table, shared.query, shared.dual)),
        model_bytes=(path / "model.safetensors").stat().st_size,
        token_bytes=(path / "tokenizer.json").stat().st_size,
        torch=torch.__version__,
        transformers=transformers.__version__,
    )
    timing, setup, data = [], [], {}
    for b in SPLITS[panel]:
        s, rows, choices = study(shared, q, b, panel == "pilot")
        timing.extend(rows)
        setup.append(s)
        data.update(choices)
        print(b, s["n"], len(timing), round(sum(r["seconds"] for r in rows), 3), flush=True)
    if sum(s["n"] for s in setup) != {"pilot": 24, "long": 1547}[panel]:
        raise ArithmeticError("Missing requests")
    name = f"stream_{panel}"
    np.savez_compressed(RESULTS / f"{name}_responses.npz", **data)
    write(f"{name}_hardware", [inputs])
    write(f"{name}_index", setup)
    write(f"{name}_live", timing)


if __name__ == "__main__":
    main(sys.argv[1])
