"""Read all paragraphs with separate small writers for questions and documents."""

import sys
import time

import numpy as np
import torch

from src.edge_data import digest
from src.shelves_read import Reference
from src.twins_data import HOME, Tokenize
from src.twins_means import tables
from src.twins_read import READERS, VARIANTS, Writer, evaluate
from src.vertex_atlas import ids
from src.vertex_data import MODEL, TOTAL, N, earlier, load, ptr, questions, text, titles
from src.vertex_study import verify

from .bearings_lists import validate_order
from .common import write
from .vertices_read import outcome
from .volume_data import full


def target(b):
    return HOME / f"orders-{b}.npz"


def check(split):
    if split not in ("val", "test"):
        raise ValueError("Check evaluation population")
    for name in (
        "TWINS",
        "TWINS-TEACHER",
        "TWINS-BANK",
        "TWINS-MEANS",
        "TWINS-TABLES",
        "TWINS-FIT",
        "TWINS-PROGRAM",
        "TWINS-QUERY",
        "TWINS-DOCUMENT",
        "TWINS-EXAM",
        "VERTICES-" + split.upper() + "_ASK",
    ):
        verify(name + ".sha256")
    if split == "test":
        verify("TWINS-VAL.sha256", ("results/twins_val_ranks.csv", "results/twins_val_scores.csv"))


def read_one(b, reader, tokenize):
    x = full(b)
    word, p = ids(b), ptr(b)
    start = time.perf_counter()
    token = tokenize.many(x["questions"])
    tokenize_time = time.perf_counter() - start
    n, g = len(token), len(p) - 1
    if n != len(x["questions"]) or g != len(x["docs"]):
        raise ValueError("Different input counts")
    # Teacher arrays enter the comparator and the single-sided controls only.
    with np.load(earlier(b), allow_pickle=False) as f:
        ref = f["scores"].astype(float) / N
    metric = Reference(ref)
    full_q, full_d = load(b, "ask"), load(b)
    out = {}
    checks = []

    def store(key, scores):
        if scores.shape != (n, g) or key in out:
            raise ValueError("Wrong scores")
        order, values = metric.metrics(scores)
        validate_order(order, n, g)
        out[key] = order.astype("<u2")
        out["metric_" + key] = values
        return outcome(values)

    store("reference", ref)
    for mode in VARIANTS:
        model = reader[mode]
        start = time.perf_counter()
        q = model.ask(token)
        ask = time.perf_counter() - start
        start = time.perf_counter()
        doc = model.book(word, p)
        build = time.perf_counter() - start
        for arm, u, v in (("query", q, full_d), ("document", full_q, doc), ("both", q, doc)):
            key = mode + "_" + arm
            start = time.perf_counter()
            result = evaluate(u, v, p)
            elapsed = time.perf_counter() - start
            stats = store(key, result.value)
            checks.append(
                dict(
                    book=b,
                    key=key,
                    requests=n,
                    groups=g,
                    positions=len(word),
                    record=doc.nbytes + p.nbytes,
                    tokenize=tokenize_time if arm != "document" else 0,
                    ask=ask if arm != "document" else 0,
                    build=build if arm != "query" else 0,
                    seconds=elapsed,
                    probes=result.probes,
                    **stats,
                )
            )
        del doc, q, v, u
    if set(k for k in out if not k.startswith("metric_")) != {"reference", *READERS}:
        raise ValueError("Wrong menu")
    fn = target(b)
    tmp = fn.with_suffix(".stage.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(fn)
    with np.load(fn, allow_pickle=False) as test:
        if set(test.files) != set(out):
            raise ValueError("Missing arrays")
        for key in out:
            np.testing.assert_array_equal(test[key], out[key])
    receipt = dict(
        book=b,
        requests=n,
        groups=g,
        positions=len(word),
        source=digest(text(b)),
        tokenizer=digest(MODEL / "tokenizer.json"),
        questions=digest(questions(b)),
        baseline=digest(earlier(b)),
        orders=digest(fn),
    )
    return receipt, checks, {key: out["metric_" + key] for key in READERS}


def main(split):
    torch.set_num_threads(1)
    check(split)
    now = time.perf_counter()
    pair = tables()
    tokenizer = Tokenize()
    reader = {k: Writer(k, pair) for k in VARIANTS}
    receipts, checks, panels = [], [], []
    for b in titles(split):
        row, scores, records = read_one(b, reader, tokenizer)
        receipts.append(row)
        checks.extend(scores)
        panels.append(records)
        print(split, b, len(scores), round(time.perf_counter() - now, 3), flush=True)
    if (
        tuple(sum(x[k] for x in receipts) for k in ("requests", "groups", "positions"))
        != TOTAL[split]
    ):
        raise ArithmeticError("Wrong population")
    summary = [dict(key=k, **outcome(np.vstack([r[k] for r in panels]))) for k in READERS]
    write(f"twins_{split}_checks", checks)
    write(f"twins_{split}_ranks", receipts)
    write(f"twins_{split}_scores", summary)
    for row in summary:
        print(row, flush=True)
    print("complete", split, round(time.perf_counter() - now, 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
