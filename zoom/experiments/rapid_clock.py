"""Charge full questions in isolation, including the returned source text."""

import json
import platform
import sys
import time

import numpy as np
import torch

from src.edge_data import digest
from src.index import BM
from src.last_service import WARM
from src.native import extension
from src.rapid import ENCODERS, Book, Prepared
from src.rapid_service import CLOCKS, DIMS, NAMES, OPTIONS, Reader, issue
from src.twins_data import HOME as WEIGHTS
from src.twins_data import Tokenize, validate_codes
from src.twins_means import TABLES, tables
from src.twins_read import Writer
from src.vertex_atlas import ids
from src.vertex_data import MODEL, load, ptr, text, titles
from src.vertex_study import verify
from src.wordpiece import Pieces

from .common import write
from .rapid_fit import load as classifiers
from .rapid_training import HOME, check
from .twins_bank import project
from .vertices_encode import encoder


def target(split, b):
    folder = HOME / "calls"
    folder.mkdir(exist_ok=True, parents=True)
    return folder / f"{split}-{b}.npz"


def prepare():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for k in ("rapid", "role", "vertices", "last"):
        extension(k)
    hardware = dict(
        system=platform.system(),
        machine=platform.machine(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        encoder=(MODEL / "model.safetensors").stat().st_size,
        tokenizer=(MODEL / "tokenizer.json").stat().st_size,
        table=TABLES.stat().st_size,
    )
    start = time.perf_counter()
    pre = Tokenize()
    pieces = Pieces(MODEL)
    tok = time.perf_counter()
    models = classifiers()
    fit = time.perf_counter()
    full = encoder().eval()
    teacher = time.perf_counter()
    hardware.update(tokenize_s=tok - start, trees_s=fit - tok, teacher_s=teacher - fit)
    students = {}
    for mode in ENCODERS:
        if mode == "original":
            continue
        t = time.perf_counter()
        students[mode] = Writer(mode, tables())
        hardware[mode + "_s"] = time.perf_counter() - t
        hardware[mode + "_bytes"] = (
            0
            if mode == "static"
            else sum(
                (WEIGHTS / (side + "-" + mode + ".safetensors")).stat().st_size
                for side in ("query", "document")
            )
        )

    def question(x):
        return project(full, x, validate_codes(x, False))

    ask = {key: model.ask for key, model in students.items()} | {"original": question}
    return pre, pieces, models, students, ask, hardware


def memory(lex):
    a = lex.matrix
    return sum(t.nbytes for t in (a.data, a.indices, a.indptr, lex.length)) + sum(
        len(word.encode()) + 4 for word in lex.vocab
    )


def reader(b, docs, setup):
    pre, pieces, models, students, ask, _ = setup
    # The unaugmented alternative only needs term scores.
    t = time.perf_counter()
    minimal = BM(docs)
    plain = time.perf_counter() - t
    t = time.perf_counter()
    z, p, clipd = pieces.many(docs)
    code_time = time.perf_counter() - t
    # Validate outside the measured writing interval on both sides.
    np.testing.assert_array_equal(z, ids(b))
    np.testing.assert_array_equal(p, ptr(b))
    start = time.perf_counter()
    book = Book(docs, z, p, pieces.drop)
    indexing = time.perf_counter() - start
    base = dict(
        book=b,
        clipped=clipd,
        documents=len(docs),
        positions=len(z),
        text=sum(len(doc.encode()) for doc in docs),
        tokenize=code_time,
        simple=plain,
        simple_bytes=memory(minimal),
        lexical=indexing,
        lexical_bytes=book.bytes() + sum(len(k.encode()) + 4 for k in book.links.vocab),
    )
    record = {}
    for mode in ENCODERS:
        t = time.perf_counter()
        if mode == "original":
            x = load(b)
        else:
            x = students[mode].book(z, p)
        written = time.perf_counter()
        record[mode] = Prepared(x, p)
        made = time.perf_counter()
        base[mode + "_create"] = written - t
        base[mode + "_expand"] = made - written
        base[mode + "_bytes"] = x.nbytes + p.nbytes
        base[mode + "_active"] = record[mode].record.size
        del x
    return Reader(pre, ask, models, book, record), base


def audit_tokens(reader, pieces, questions):
    other, _, clipped = pieces.many(questions, False)
    tokens = reader.tokenize.many(questions)
    np.testing.assert_array_equal(tokens, other.reshape(tokens.shape))
    for src, z in zip(questions, tokens, strict=True):
        np.testing.assert_array_equal(reader.tokenize.single(src)[0], z)
    return clipped


def run(b, split, setup):
    x = json.loads(text(b).read_bytes())
    docs, asks = x["docs"], x["questions"]
    app, details = reader(b, docs, setup)
    if split == "pilot":
        asks = asks[:5]
    details["clipped_q"] = audit_tokens(app, setup[1], asks)
    reps = 1 if split == "val" else 2
    for p in OPTIONS:
        app.reply(WARM, p).audit(docs)
    shape = (reps, len(asks), len(OPTIONS))
    results = np.full((*shape, 8), 65535, "<u2")
    metrics = np.full((*shape, len(DIMS)), -1, "i8")
    for r, i, k, ordinal in issue(b, len(asks), reps):
        out = app.reply(asks[i], OPTIONS[k])
        out.audit(docs)
        results[r, i, k] = out.ids
        metrics[r, i, k] = [*out.elapsed, *out.charges, ordinal]
    if reps == 2:
        np.testing.assert_array_equal(results[0], results[1])
        np.testing.assert_array_equal(
            metrics[0, ..., len(CLOCKS) : -1], metrics[1, ..., len(CLOCKS) : -1]
        )
    if results.max() >= len(docs) or metrics.min() < 0:
        raise ArithmeticError("Incomplete panel")
    fn = target(split, b)
    np.savez_compressed(fn, keys=results[0], metrics=metrics, columns=DIMS, names=NAMES)
    row = dict(
        book=b,
        n=len(asks),
        calls=int(np.prod(shape)),
        seconds=metrics[..., 0].sum() * 1e-9,
        source=digest(text(b)),
        sha256=digest(fn),
    )
    return details, row


def main(split):
    if split not in ("pilot", "val", "test"):
        raise ValueError("Check evaluation population")
    group = "val" if split == "pilot" else split
    check(group)
    verify("RAPID-FIT.sha256")
    verify("RAPID-READ.sha256")
    if split == "test":
        verify("RAPID-CHOICE.sha256")
    setup = prepare()
    summary = []
    calls = []
    started = time.perf_counter()
    print(setup[-1], len(OPTIONS), flush=True)
    for b in (16,) if split == "pilot" else titles(group):
        details, row = run(b, split, setup)
        summary.append(details)
        calls.append(row)
        print(
            split,
            b,
            row["calls"],
            round(row["seconds"], 3),
            round(time.perf_counter() - started, 3),
            flush=True,
        )
    for k, values in (("costs", summary), ("calls", calls), ("hardware", [setup[-1]])):
        write("rapid_" + split + "_" + k, values)


if __name__ == "__main__":
    main(sys.argv[1])
