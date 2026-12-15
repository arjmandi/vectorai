"""Interleave actual two-thread services on groups of previously unseen documents.

Write only numerical traces and invoices, never the serialized document content.
"""

import json
import os
import resource
import sys
import time

import numpy as np

from experiments.laya_fetch import prepare
from src.clause_data import CACHE, raw, read
from src.clause_serve import extract
from src.clean_serve import additive, packed, payload, small
from src.opinion_buy import order

JOBS = (
    "one_new",
    "one_direct",
    "early_new",
    "early_direct",
    "shared",
    "early",
    "lexical",
    "first",
    "laya",
    "batch17",
)
DIR = CACHE / "clean-live"


def clocks(artifact):
    t0 = time.perf_counter()
    import torch

    torch.set_num_threads(2)
    from laya_evidence import EvidenceExtractor

    from experiments.clause_calibrate import DEST
    from experiments.clause_inference import restore
    from experiments.clause_lex import combine, vectorizers
    from experiments.clause_service import calibrate
    from experiments.clean_choose import SELECT
    from experiments.nonempty_select import OUT
    from experiments.opinion_select import check
    from src.clause_serve import LexicalReader, SharedReader

    elapsed = dict(imports=time.perf_counter() - t0)
    t = time.perf_counter()
    frozen = check()["first"]
    thresholds = json.loads(SELECT.read_bytes())
    specs = {
        k: json.loads((DEST / (k + ".json")).read_bytes()) for k in ("shared", "early", "lexical")
    }
    selection = {k: json.loads((OUT / (k + ".json")).read_bytes()) for k in ("one", "early")}
    elapsed["spec"] = time.perf_counter() - t
    t = time.perf_counter()
    lex = LexicalReader(vectorizers, combine)
    elapsed["lexical"] = time.perf_counter() - t
    t = time.perf_counter()
    model = restore("mean")
    shared = SharedReader(model, "full")
    early = SharedReader(model, "early")
    elapsed["shared"] = time.perf_counter() - t
    t = time.perf_counter()
    net = EvidenceExtractor.from_pretrained(
        str(artifact), device="cpu", precision="fp32", batch_size=8
    )
    elapsed["laya"] = time.perf_counter() - t
    if net.input_cfg.max_claims_per_pass != 4 or net.tau_default != 0.88:
        raise ValueError("Check published settings")
    thresholds.update(laya=0.88, batch17=0.88)
    return dict(
        models={"lexical": lex, "shared": shared, "early": early, "public": net},
        specs=specs,
        shape=selection,
        threshold=thresholds,
        first=frozen,
        calibrate=calibrate,
    ), elapsed


def invoke(book, docs, pool, name):
    t0 = time.perf_counter()
    network = pool["models"]
    spec = None
    if name in ("laya", "batch17"):
        u, v, work = packed(network["public"], book, docs, 4 if name == "laya" else 17)
        t1 = time.perf_counter()
        setup = ["laya"]
    else:
        if "_" in name:
            profile, rule = name.split("_")
            spec = pool["shape"][profile][rule]
            keys = ["early" if profile == "early" else "shared", "lexical"]
        else:
            keys = ["shared", "lexical"] if name == "first" else [name]
        setup = ["spec", *["shared" if k == "early" else k for k in keys]]
        x = {}
        work = dict(passes=0, groups=len(book), windows=0, input_tokens=0)
        for k in keys:
            reader = network[k]
            reader.prepare(book, docs)
            x[k] = reader.buy(0, 17)
            bill = reader.work
            work["input_tokens"] += bill.tokens
            work["passes"] += bill.windows
            work["windows"] += bill.windows
        t1 = time.perf_counter()
        transformed = {k: pool["calibrate"](book, x[k], pool["specs"][k]) for k in keys}
        u, v = small(book, x, transformed, name, pool["first"], spec)
    t2 = time.perf_counter()
    z = additive(book, u)
    t3 = time.perf_counter()
    response = payload(book, u, v, pool["threshold"][name], z)
    stop = time.perf_counter()
    rec = dict(
        method=name,
        n=len(book),
        questions=len(book) * len(book.keys),
        read_s=t1 - t0,
        post_s=t2 - t1,
        view_s=t3 - t2,
        emit_s=stop - t3,
        total_s=stop - t0,
        bytes=len(response),
        **work,
    )
    return u, v.astype(np.int8), z, setup, rec


def run(stage, restart=False):
    if stage not in ("pilot", "test"):
        raise ValueError(stage)
    t = time.perf_counter()
    artifact = prepare()
    verification = time.perf_counter() - t
    b = read("test" if stage == "test" else "dev")
    docs = [{k: d[k] for k in ("text", "spans")} for d in raw(b.name)["documents"]]
    groups = order(b.text)
    if stage == "pilot":
        groups = [groups[0][:1]]
    root = DIR / stage
    root.mkdir(exist_ok=True, parents=True)
    devices, elapsed = clocks(artifact)
    elapsed["verification"] = verification
    print("prepared", elapsed, flush=True)
    (root / ("setup_restart.json" if restart else "setup.json")).write_text(
        json.dumps(elapsed, indent=2) + "\n"
    )
    g = np.random.default_rng(663)
    for i, ids in enumerate(groups):
        jobs = g.permutation(JOBS)
        dest = root / f"observed_{i}.npz"
        if dest.exists() and restart:
            with np.load(dest) as f:
                assert np.array_equal(f["ids"], ids) and np.array_equal(f["jobs"], jobs)
            continue
        part = extract(b, ids)
        texts = [docs[k] for k in ids]
        traces = dict(ids=ids, jobs=jobs)
        rows = []
        for index, name in enumerate(jobs):
            u, v, z, setup, row = invoke(part, texts, devices, name)
            if not np.isfinite(u).all():
                raise ArithmeticError("Nonfinite span")
            traces[name + "_u"] = u
            traces[name + "_v"] = v
            traces[name + "_z"] = z
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rows.append(
                dict(group=i, number=index, cold=sum(elapsed[k] for k in setup), peak=peak, **row)
            )
            print(
                stage,
                i,
                index,
                name,
                row["input_tokens"],
                round(row["total_s"], 4),
                peak,
                flush=True,
            )
        traces["invoice"] = np.asarray(json.dumps(rows, allow_nan=False))
        with open(root / "current.part", "wb") as stream:
            np.savez_compressed(stream, **traces)
        os.replace(root / "current.part", dest)
    print("finish", stage, len(groups), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], "resume" in sys.argv)
