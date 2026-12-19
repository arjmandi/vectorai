"""Reconstruct the first-stage views from the original ungraded token and question streams."""

import gc
import sys
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch

from src.beacon import observation, require
from src.beacon_record import PANELS, read
from src.data import CACHE
from src.gather import Map, Tokens, normalized, pack
from src.velocity_store import check_seals

from .beacon_grade import single
from .common import write
from .literary_bert import Encoder
from .nearby_data import BANK, file_digest
from .nearby_stream import PROMPT, questions, streams

HOME = CACHE / "scout"


@torch.inference_mode()
def intermediate(net, tokens, ptr, query, limit=None):
    """Nine frozen blocks. Reinsert only the delimiters and query prefix of the original encoder."""
    prefix = np.array(net.tokenizer.encode(PROMPT if query else "").ids[:-1], dtype=np.int64)
    require(
        prefix[0] == 101 and (len(prefix) > 1) == query and ptr[0] == 0 and ptr[-1] == len(tokens),
        "Wrong wrapper",
    )
    n = len(ptr) - 1 if limit is None else limit
    length = np.diff(ptr)[:n]
    require(n > 0 and length.min() > 0 and length.max() + len(prefix) + 1 <= 384, "Invalid context")
    order = np.argsort(length, kind="stable")
    out = np.empty((ptr[n], 384), "f2")
    for start in range(0, n, 48):
        ix = order[start : start + 48]
        a = len(prefix)
        data = np.zeros((len(ix), a + length[ix].max() + 1), np.int64)
        data[:, :a] = prefix
        for row, k in enumerate(ix):
            data[row, a : a + length[k]] = tokens[ptr[k] : ptr[k + 1]]
            data[row, a + length[k]] = 102
        x = torch.from_numpy(data)
        y = net.model(input_ids=x, attention_mask=(x != 0).long()).last_hidden_state.numpy()
        for row, k in enumerate(ix):
            out[ptr[k] : ptr[k + 1]] = y[row, a : a + length[k]]
    require(np.isfinite(out).all(), "Not a representation")
    return out


def pilot(net):
    rows = []
    for query in (False, True):
        name = "query" if query else "doc"
        with np.load(BANK / f"tune_{name}.npz") as f:
            n = 240
            x = intermediate(net, f["ids"], f["ptr"], query, n)
            same = f["x"][: len(x)]
        delta = abs(x.astype("f") - same.astype("f"))
        e = np.linalg.norm(x.astype("f") - same, axis=1) / np.linalg.norm(same.astype("f"), axis=1)
        require(e.max() < 0.002, "Different state or prefix")
        r = dict(
            part=name,
            rows=n,
            tokens=len(x),
            max_relative=e.max(),
            max_absolute=delta.max(),
            mean_absolute=delta.mean(),
            same=(delta == 0).mean(),
        )
        print(r, flush=True)
        rows.append(r)
    return rows


def prepare(net, panel, strings, proj):
    y = observation(read(panel, "open", single(panel)))
    s = streams(panel, y, strings)
    require(len(s.qp) == 10001, "Changed question count")
    mark = perf_counter()
    d = intermediate(net, s.document, s.dp, False)
    t = perf_counter()
    codes = pack(proj.forward(d))
    del d
    dp = normalized(codes)
    td = perf_counter()
    print(panel, "doc", len(codes), round(td - mark, 3), flush=True)
    q = intermediate(net, s.question, s.qp, True)
    tq = perf_counter()
    u, g = proj.forward(q, True)
    del q
    ready = perf_counter()
    tok = Tokens(u, g, s.qp, dp, s.dp)
    x = tok.analyze(y, s.addresses)
    done = perf_counter()
    name = HOME / f"{panel}.npz"
    arrays = dict(maps=x, q=u, g=g, d=codes)
    np.savez(name, **arrays)
    with np.load(name) as f:
        require(all(np.array_equal(v, f[k]) for k, v in arrays.items()), "Changed positions")
    print(panel, "query", len(u), round(done - td, 3), flush=True)
    return dict(
        panel=panel,
        n=len(s.addresses),
        queries=len(u),
        documents=len(s.dp) - 1,
        tokens=len(codes),
        index_bytes=codes.nbytes,
        doc_seconds=t - mark,
        code_seconds=td - t,
        query_seconds=tq - td,
        project_seconds=ready - tq,
        all_views=done - ready,
        content=sha256(x.tobytes()).hexdigest(),
        bytes=name.stat().st_size,
        sha=file_digest(name),
    )


def main(small):
    torch.set_num_threads(1)
    check_seals("SCOUT-PREP", "GATHER-FIT", "GATHER-CODE")
    encoder = Encoder()
    encoder.model.encoder.layer = encoder.model.encoder.layer[:9]
    require(len(encoder.model.encoder.layer) == 9, "No intermediate encoder")
    test = pilot(encoder)
    if small:
        return
    proj = Map()
    HOME.mkdir(exist_ok=True, parents=True)
    strings = questions()
    rows = []
    for panel in PANELS:
        rows.append(prepare(encoder, panel, strings, proj))
        gc.collect()
    write("scout_pilot", test)
    write("scout_prepare", rows)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["pilot"]), "Usage: [pilot]")
    main(len(sys.argv) == 2)
