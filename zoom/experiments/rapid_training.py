"""Training examples for the compact question and document service."""

import sys
import time

import numpy as np
import torch

from src.data import CACHE
from src.edge_data import digest
from src.fragment_rank import marks
from src.rapid import ENCODERS, LEX, NOMINAL, Book, Prepared
from src.twins_data import Tokenize
from src.twins_means import tables
from src.twins_read import Writer
from src.vertex_atlas import ids
from src.vertex_data import MODEL, load, ptr, titles
from src.vertex_study import verify
from src.wordpiece import Pieces

from .common import write
from .volume_data import full, gold

HOME = CACHE / "rapid"


def models():
    p = tables()
    return {k: Writer(k, p) for k in ENCODERS if k != "original"}


def file(b):
    if b not in titles("train"):
        raise ValueError("Check training edition")
    return HOME / f"samples-{b}.npz"


def check(split):
    if split not in ("train", "val", "test"):
        raise ValueError("Invalid group")
    for name in (
        "RAPID-PLAN",
        "TWINS-EXAM",
        "TWINS-TABLES",
        "TWINS-QUERY",
        "TWINS-DOCUMENT",
        "ROLES-FEATURES",
        "VERTICES-" + split.upper() + "_CODES",
        "VERTICES-" + split.upper() + "_DOCS",
        "VERTICES-" + split.upper() + "_ASK",
    ):
        verify(name + ".sha256")


def example(b, writers, pilot=False):
    if b not in titles("train"):
        raise ValueError("Wrong training split")
    x = full(b)
    pieces = Pieces(MODEL)
    raw, p, clipd = pieces.many(x["docs"])
    np.testing.assert_array_equal(raw, ids(b))
    np.testing.assert_array_equal(p, ptr(b))
    tok = Tokenize()
    ask = x["questions"]
    q = tok.many(ask)
    q2, _, clipq = pieces.many(ask, False)
    np.testing.assert_array_equal(q, q2.reshape(q.shape))
    t = time.perf_counter()
    book = Book(x["docs"], raw, p, pieces.drop)
    keys, bm = map(np.stack, zip(*(book.proposals(s, NOMINAL) for s in ask), strict=True))
    keep, hit, count = marks(gold(b), keys)
    base = np.stack([book.features(q[i], keys[i], bm[i]) for i in keep])
    observations = dict(lex=base, y=hit, positions=keys[keep], index=keep)
    if base.shape != (len(keep), NOMINAL, LEX):
        raise AssertionError("Check proposal layout")
    times = dict(lexical=time.perf_counter() - t)
    for k in ENCODERS:
        start = time.perf_counter()
        if k == "original":
            mat = load(b)
            questions = load(b, "ask")
        else:
            mat = writers[k].book(raw, p)
            questions = writers[k].ask(q)
        d = Prepared(mat, p)
        a = np.stack([d.field(questions[i], keys[i], q[i]) for i in keep])
        if not np.isfinite(a).all() or a.shape != (len(keep), NOMINAL, 70):
            raise ArithmeticError("Feature mismatch")
        if pilot:
            for i, row in zip(keep, a, strict=True):
                np.testing.assert_allclose(d.scores(questions[i], keys[i]), row[:, 0], atol=1e-6)
        observations[k] = a
        times[k] = time.perf_counter() - start
        del d, mat
    h = ""
    if not pilot:
        dest = file(b)
        stage = dest.with_suffix(".stage.npz")
        np.savez(stage, **observations)
        stage.replace(dest)
        h = digest(dest)
    return dict(
        book=b,
        documents=len(x["docs"]),
        positions=len(raw),
        requests=len(ask),
        eligible=len(keep),
        document_clip=clipd,
        question_clip=clipq,
        hits=int(hit.sum()),
        possible=int(count.sum()),
        complete=int((hit.sum(1) == count).sum()),
        **times,
        sha256=h,
    )


def main(phase):
    if phase not in ("pilot", "train"):
        raise ValueError("Check phase")
    check("train")
    HOME.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    readers = models()
    results = []
    start = time.perf_counter()
    for b in (0,) if phase == "pilot" else titles("train"):
        row = example(b, readers, phase == "pilot")
        results.append(row)
        print(
            b,
            row["eligible"],
            row["hits"],
            row["complete"],
            round(time.perf_counter() - start, 4),
            flush=True,
        )
    if phase == "train":
        write("rapid_samples", results)


if __name__ == "__main__":
    main(sys.argv[1])
