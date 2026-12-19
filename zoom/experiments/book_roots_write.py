"""Write original MiniLM paragraph observations and graph codes without reference labels."""

import json
import sys
import time

import numpy as np
import torch

from src.book_roots import (
    BASE,
    BOOKS,
    CACHE,
    HOME,
    MINI,
    OLD,
    OUT,
    SPANS,
    aggregate,
    census,
    check,
    dest,
    emit,
    guard,
    level,
    mini_meta,
    on_disk,
    original,
    prepare,
    publish,
    receipt,
    save,
    seals,
    sha,
    source,
    stamp,
    unpack,
)

from .rays_encode import pad

STAGES = ("graph", "raw", "ask")
BATCH = 32
LIMIT = 96
THREADS = 2


@torch.inference_mode()
def embed(enc, seq, ends, sizes):
    t = enc.tok
    a = []
    for i in range(0, len(seq), BATCH):
        rows = seq[i : i + BATCH]
        ids, mask, valid = pad(rows, t.cls_token_id, t.sep_token_id, t.pad_token_id)
        check(np.array_equal(valid.sum(1).numpy(), sizes[i : i + BATCH]))
        out = enc.model(input_ids=ids, attention_mask=mask)
        pooled = (out.last_hidden_state * mask[:, :, None]).sum(1)
        a.append(pooled.numpy())
    return aggregate(np.concatenate(a), ends, sizes + 2)


def tokenize(enc, docs, questions, ref):
    seq = [
        enc.tok(text, add_special_tokens=False, verbose=False)["input_ids"]
        for text in (docs, questions)
    ]
    check(sum(map(len, seq[0])) == int(ref["wordpieces"]))
    check(max(map(len, seq[1])) <= 254)
    return prepare(seq[0], LIMIT), prepare(seq[1], 254)


def crosscheck(enc, docs, questions, bodies, asks):
    chosen = []
    for i, (left, right) in enumerate(zip(bodies[1][:-1], bodies[1][1:], strict=True)):
        if right == left + 1:
            chosen.append(i)
        if len(chosen) == BATCH:
            break
    check(len(chosen) == BATCH)
    errs = []
    for arr, texts, sel in (
        (bodies, docs, chosen),
        (asks, questions, list(range(min(len(questions), BATCH)))),
    ):
        seq, ends, sizes = arr
        slots = ends[sel]
        groups = [seq[i] for i in slots]
        # Independent library tokenizer and model.features path, same padding.
        expected = enc.features([texts[i] for i in sel])["hidden"]
        got = embed(enc, groups, np.arange(len(groups) + 1), sizes[slots])
        errs.append(float(abs(got - expected).max()))
    check(max(errs) < 1e-6, errs)
    return errs


def graph(h, words, mem, verify):
    record = dict(words=words)
    timing = {}
    for s in SPANS:
        before = time.perf_counter()
        z = level(h, s, mem)
        timing["level" + str(s)] = time.perf_counter() - before
        record.update({f"{k}_{s}": v for k, v in vars(z).items()})
        unpack(record, mem, s)
    size = min(len(h), 2048)
    chk = mem.encode_level(h[:size], np.ones(size, "uint16"), 1)
    alt = level(h[:size], 1, mem)
    for k in vars(chk):
        check(np.array_equal(vars(chk)[k], vars(alt)[k]), k)
    if verify:
        for s in SPANS:
            z = unpack(record, mem, s)
            c = mem.unit(mem.coefficients(z.code))
            check(np.array_equal(z.edges, level_links(c)), s)
    return record, timing, size


def level_links(c):
    # Independent row traversal with an unequal last block.
    i = np.arange(len(c))
    ids = np.empty(len(c), "i")
    for start in range(0, len(c), 128):
        js = i[start : start + 128]
        scores = c[js] @ c.T
        scores[np.arange(len(js)), js] = -np.inf
        ids[js] = scores.argmax(1)
    return np.column_stack((i, np.maximum(i - 1, 0), np.minimum(i + 1, len(i) - 1), ids))


def store(b, act, raw, doc, q, price, model, logical, times):
    record = logical.copy()
    for tag, a in (("graph", doc), ("raw", dict(hidden=raw)), ("ask", dict(hidden=q))):
        path = dest(tag, b)
        save(path, a, act)
        record.update(
            {
                tag + "_sha": sha(path),
                tag + "_values": stamp(a),
                tag + "_bytes": sum(v.nbytes for v in a.values()),
                tag + "_file": path.stat().st_size,
            }
        )
    check(record["graph_bytes"] == price.nbytes + sum(len(doc[f"code_{s}"]) * 222 for s in SPANS))
    check(record["raw_bytes"] == 1536 * len(price) and record["ask_bytes"] == 1536 * len(q))
    for s in SPANS:
        unpack(doc, model, s)
    if act == "verify":
        check(on_disk("write", b)["record"] == record, b)
    return dict(record=record, timing=dict(book=b, **times))


def one(b, ref, enc, mem, act):
    before = time.perf_counter()
    path = source(b)
    check(sha(path) == ref["raw_sha"])
    obj = json.loads(path.read_bytes())
    check(set(obj) == {"docs", "questions", "offsets"})
    docs, questions = obj["docs"], obj["questions"]
    check(len(docs) == int(ref["paragraphs"]) and len(questions) == int(ref["n"]))
    words = np.array([len(t.split()) for t in docs], dtype="i")
    check(int(words.sum()) == int(ref["words"]) and words.min() > 0)
    bodies, asks = tokenize(enc, docs, questions, ref)
    start = time.perf_counter()
    err_doc, err_query = crosscheck(enc, docs, questions, bodies, asks)
    t0 = time.perf_counter()
    if act == "pilot":
        n = min(384, len(docs))
        stop = bodies[1][n]
        bodies = (bodies[0][:stop], bodies[1][: n + 1], bodies[2][:stop])
        words = words[:n]
    h = embed(enc, *bodies)
    t1 = time.perf_counter()
    q = embed(enc, *asks)
    t2 = time.perf_counter()
    doc, times, check_n = graph(h, words, mem, act != "export")
    t3 = time.perf_counter()
    logical = dict(
        book=b,
        paragraphs=len(words),
        questions=len(q),
        words=int(words.sum()),
        pieces=int(bodies[2].sum()),
        chunks=len(bodies[0]),
        multi=int((np.diff(bodies[1]) > 1).sum()),
        query_tokens=int(asks[2].sum()),
        document_positions=int((bodies[2] + 2).sum()),
        query_positions=int((asks[2] + 2).sum()),
        compared_edges=check_n,
        document_error=err_doc,
        question_error=err_query,
        level1_bytes=len(words) * 222,
        word_bytes=words.nbytes,
    )
    timing = dict(
        load_and_tokenize=start - before,
        parity=t0 - start,
        encode_docs=t1 - t0,
        encode_questions=t2 - t1,
        graph_and_check=t3 - t2,
        **times,
    )
    if act == "pilot":
        print(logical, timing, flush=True)
        return None
    t4 = time.perf_counter()
    result = store(b, act, h, doc, q, words, mem, logical, timing)
    result["timing"]["storage_check"] = time.perf_counter() - t4
    return result


def write_rules():
    print(
        "torch",
        torch.__version__,
        "numpy",
        np.__version__,
        "threads",
        torch.get_num_threads(),
        flush=True,
    )
    check(torch.get_num_threads() == THREADS)
    guard(
        [CACHE, OLD / "tmp", OUT],
        [
            MINI,
            *[source(b) for b in BOOKS],
            *[dest(s, b) for b in BOOKS for s in STAGES],
            *[dest(s, b).with_suffix(".pending") for b in BOOKS for s in STAGES],
            HOME / "receipts",
            OUT / "book_roots_encoder.csv",
            OUT / "novel_controls_inputs.csv",
        ],
    )


def merge(act):
    d = [on_disk("write", b) for b in BOOKS]
    v = [on_disk("check", b) for b in BOOKS]
    check([x["record"] for x in d] == [x["record"] for x in v])
    for b, item in zip(BOOKS, d, strict=True):
        check(item["record"]["book"] == b)
        for tag in STAGES:
            check(sha(dest(tag, b)) == item["record"][tag + "_sha"])
    for k, table in (
        ("write", [x["record"] for x in d]),
        ("write_time", [x["timing"] for x in d]),
        ("check_time", [x["timing"] for x in v]),
    ):
        emit(k, table, act)
    print("merged", act, len(d), sum(v["record"]["pieces"] for v in d))


def run(act, *todo):
    seals(*BASE)
    if act == "merge":
        return merge(*todo)
    check(act in ("pilot", "export", "verify"))
    torch.set_num_threads(THREADS)
    p, m = original("encoder", "memory")
    mini_meta()
    refs = census()
    write_rules()
    enc = p.Encoder()
    chosen = tuple(map(int, todo)) or BOOKS
    stage = "check" if act == "verify" else "write"
    check(set(chosen) <= set(BOOKS))
    for b in chosen:
        f = receipt(stage, b)
        if act != "pilot" and f.exists():
            snap = on_disk(stage, b)
            check(snap["record"]["book"] == b)
            for tag in STAGES:
                check(sha(dest(tag, b)) == snap["record"][tag + "_sha"])
            print(act, b, "completed earlier", flush=True)
            continue
        result = one(b, refs[b], enc, m, act)
        if act == "pilot":
            return
        publish(f, result)
        print(
            act,
            b,
            result["record"]["chunks"],
            round(result["timing"]["encode_docs"], 3),
            result["record"]["graph_values"][:16],
            flush=True,
        )


if __name__ == "__main__":
    run(*sys.argv[1:])
