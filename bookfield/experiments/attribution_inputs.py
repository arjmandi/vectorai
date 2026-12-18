"""Reconstruct the original query inputs, a separate full reference, and the direct control."""

import json
import sys

import numpy as np
import torch

from src.encoder import TRAIN, Encoder
from src.memory import unit
from src.tokenflow import token_read

from .attribution import check, checksum, record, verify_plan
from .common import BOOKS, DATA, OUT, TMP, labels, read, token
from .inversion import fit, quantize


def direct_probe(mode):
    # Same training titles, data order and ridge penalty as experiments.inversion.
    check(tuple(TRAIN) == ("glass", "wild") and not set(TRAIN) & set(BOOKS))
    x = np.concatenate([token(b, "hidden") for b in TRAIN]).astype("f")
    ids = np.concatenate([token(b, "ids") for b in TRAIN])
    target = np.load(OUT / "dictionary.npy")[ids]
    mu, sd = x.mean(0), np.maximum(x.std(0), 0.00001)
    check(np.array_equal(unit(np.load(TMP / "vocab.npy")), np.load(OUT / "dictionary.npy")))
    # Identity takes the same coordinate, regardless of its neighboring values.
    codes = quantize(x, mu, sd, 3)
    del x
    levels = np.linspace(-1, 1, 8, dtype="f")
    check(np.array_equal(levels[codes[:23]], token_read(codes[:23], 3, method="identity")))
    w = fit(levels[codes], target)
    record("direct_probe", {"weights": w}, mode)
    print("training only", *TRAIN, len(target), w.shape, flush=True)


def projections(mode):
    spec = json.loads((DATA / "sources.json").read_text())["encoder"]
    for file, digest in spec["files"].items():
        check(checksum(TMP / "minilm" / file) == digest, file)
    enc = Encoder()
    for b in BOOKS:
        questions = [r["question"] for r in labels(b)]
        p, f = enc.features(questions, True)
        hidden = np.load(OUT / f"{b}-queries.npy")
        check(np.max(abs(p["hidden"] - hidden)) < 1e-5)
        lengths = [len(enc.tok.encode(x, add_special_tokens=False)) for x in questions]
        cuts = np.r_[0, np.cumsum(lengths)]
        q = f["q"]
        check(q.shape == (cuts[-1], 384) and len(questions) == 36)
        record("queries_" + b, dict(cuts=cuts, q=q), mode)
        print(b, "question positions", q.shape, flush=True)


def reference(mode):
    from .attribution import get
    from .distill import teacher, tensor

    for b in BOOKS:
        q = get("queries_" + b)["q"].astype("f")
        ref = []
        for j in range(12):
            sl = slice(j * 32, (j + 1) * 32)
            k, v = (tensor(token(b, kind)[:, sl].astype("f")) for kind in ("k", "v"))
            ref.append(teacher(q[:, sl], k, v))
        full = np.concatenate(ref, axis=1)
        record("teacher_" + b, {"full": full}, mode)
        r = next(r for r in read("all_results") if r["book"] == b and r["group"] == "questions")
        check(full.shape == (int(r["N"]), 384))
        print(b, "teacher responses for grading", full.shape, flush=True)


def run(mode):
    verify_plan()
    torch.set_num_threads(1)
    direct_probe(mode)
    projections(mode)
    reference(mode)


if __name__ == "__main__":
    run(sys.argv[1])
