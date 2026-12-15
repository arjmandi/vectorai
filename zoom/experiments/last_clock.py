"""Time complete independent calls to the frozen book readers, one CPU thread each."""

import csv
import json
import platform
import sys
import time
from hashlib import sha256

import numpy as np
import torch

from src.edge_data import digest
from src.index import BM
from src.last_live import Coarse, Fine, Full
from src.last_service import PLAIN, READERS, WARM, Book, schedule
from src.native import extension
from src.twins_data import Tokenize, validate_codes
from src.vertex_atlas import BANK
from src.vertex_data import FOLDER, MODEL, RESULTS, ptr, source, text, titles
from src.vertex_packet import restore
from src.vertex_study import read_csv, verify

from .common import write
from .last_kernel import atlas, identity
from .last_read import load_prices
from .twins_bank import project
from .vertices_encode import encoder

OUTPUT = FOLDER / "calls"
DIMS = ("seconds", "encode", "first", "second", "display", "depth", "calls", "bytes", "position")


class Query:
    def __init__(self):
        self.model = encoder()
        self.model.eval()
        self.pre = Tokenize()

    def __call__(self, s):
        u = self.pre.single(s)
        return project(self.model, u, validate_codes(u, False))[0]


def check_contract(split):
    for manifest in (
        "VERTICES-MENU",
        "VERTICES-CHOICES",
        "LAST-LIVE",
        "LAST-CLOCK",
        "LAST-TRIAL",
        "LAST-KERNEL",
        "LAST-PICK",
        "LAST-PRICES",
        "TWINS-BANK",
        "LAST-CALLS",
    ):
        verify(manifest + ".sha256")
    with (RESULTS / "last_pick.csv").open() as f:
        choices = {r["group"]: int(r["setting"]) for r in csv.DictReader(f)}
    if choices != {"direct": 128, "compact": 8}:
        raise ValueError("Check frozen kernels")
    verify(f"VERTICES-{split.upper()}-READY.sha256")
    if split == "test":
        for tag in ("VERTICES-TEST-READ", "LAST-READ", "LAST-PRACTICE"):
            verify(tag + ".sha256")


def startup():
    torch.set_num_threads(1)
    if torch.get_num_threads() != 1:
        raise ValueError("Check thread count")
    for mod in ("last", "vertices"):
        extension(mod)
    start = time.perf_counter()
    model = Query()
    e = time.perf_counter()
    shared = atlas()
    a = time.perf_counter()
    info = dict(
        system=platform.system(),
        machine=platform.machine(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        encoder_seconds=e - start,
        atlas_seconds=a - e,
        encoder=(MODEL / "model.safetensors").stat().st_size,
        tokenizer=(MODEL / "tokenizer.json").stat().st_size,
        atlas=BANK.stat().st_size,
    )
    return model, shared, info


def open_one(b, split, label, shared, docs):
    if label == "original":
        route = source(b)
        check = next(r for r in read_csv(split + "_docs") if int(r["book"]) == b)
        p = ptr(b)
        start = time.perf_counter()
        if digest(route) != check["record"]:
            raise ValueError("Wrong baseline")
        matrix = np.load(route, allow_pickle=False)
        index = Full(matrix, p)
        elapsed = time.perf_counter() - start
        return index, elapsed, matrix.nbytes + p.nbytes, index.size
    if label == "bm":
        start = time.perf_counter()
        index = BM(docs)
        elapsed = time.perf_counter() - start
        x = index.matrix
        size = sum(y.nbytes for y in (x.data, x.indices, x.indptr, index.length))
        keys = sum(len(k.encode("utf-8")) + 4 for k in index.vocab)
        return index, elapsed, size + keys, size + keys
    path, h, key = identity(b, split, "rate12" if label == "fine" else label)
    start = time.perf_counter()
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != h:
        raise ValueError("Wrong context record")
    mem = restore(blob, shared, key)
    index = Fine(mem, 8) if label == "fine" else Coarse(mem)
    elapsed = time.perf_counter() - start
    return index, elapsed, len(blob), index.size


def prepare(b, split, model, shared, docs):
    records = []
    data = {}
    for label in PLAIN:
        item, seconds, stored, resident = open_one(b, split, label, shared, docs)
        records.append(dict(book=b, label=label, seconds=seconds, stored=stored, resident=resident))
        data[label] = item
    return Book(model, docs, data, load_prices(), 128), records


def test(b, split, model, shared):
    source_data = json.loads(text(b).read_bytes())
    docs = source_data["docs"]
    questions = source_data["questions"]
    indexes = np.arange(len(questions)) if split == "test" else np.arange(min(len(questions), 4))
    app, setup = prepare(b, split, model, shared, docs)
    for arm in READERS:
        app.serve(WARM, arm).confirm(docs)
    n = len(indexes)
    shape = (2, n, len(READERS))
    memo = np.zeros((*shape, len(DIMS)), dtype=float)
    out = np.full((*shape, 8), 65535, dtype="<u2")
    for trial, i, ordinal, arm in schedule(n, b):
        reply = app.serve(questions[indexes[i]], arm)
        reply.confirm(docs)
        point = (trial, i, READERS.index(arm))
        out[point] = reply.ids
        stats = dict(
            **reply.times,
            depth=reply.depth,
            calls=reply.calls,
            bytes=sum(map(len, reply.excerpts)),
            position=ordinal,
        )
        memo[point] = [stats[k] for k in DIMS]
    np.testing.assert_array_equal(out[0], out[1])
    np.testing.assert_array_equal(memo[0, ..., 5:8], memo[1, ..., 5:8])
    if not np.all(memo[..., 0] > 0) or out.max() >= len(docs):
        raise ValueError("Missing or repeated request")
    file = OUTPUT / f"{b}.npz"
    np.savez_compressed(file, times=memo, ids=out[0], methods=READERS, index=indexes, headers=DIMS)
    summary = dict(
        book=b,
        requests=n,
        calls=np.prod(shape),
        seconds=memo[..., 0].sum(),
        source=digest(text(b)),
        sha256=digest(file),
    )
    return setup, summary


def main(split):
    if split not in ("val", "test"):
        raise ValueError("Use val or test")
    check_contract(split)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    model, shared, info = startup()
    setup = []
    calls = []
    now = time.perf_counter()
    print(info, flush=True)
    for b in titles(split):
        x, y = test(b, split, model, shared)
        setup.extend(x)
        calls.append(y)
        print(
            b, y["calls"], round(y["seconds"], 3), round(time.perf_counter() - now, 3), flush=True
        )
    for key, rows in (("setup", setup), ("calls", calls), ("hardware", [info])):
        write("last_" + split + "_" + key, rows)


if __name__ == "__main__":
    main(sys.argv[1])
