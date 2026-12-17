"""Regrade immutable zero-shot book rankings under one external context convention."""

import csv
import hashlib
import sys
import time
from functools import lru_cache

import numpy as np
from tokenizers import Tokenizer

from src.data import CACHE, RESULTS
from src.folio_data import FOLDER
from src.velocity_store import check_seals
from src.voice_encoder import digest
from src.wisteria import METHODS, TOKENIZER, WIDTHS, contexts, direct, measure, ordered, reference

from .common import write
from .guten_capture import METHODS as ORIGINAL
from .guten_capture import OUTPUT, verify_ranks
from .guten_data import catalog, inputs, require
from .guten_marks import labels

AREA = CACHE / "wisteria"


def config():
    check_seals("GUTEN-OBSERVATIONS", "WISTERIA-PLAN", "WISTERIA-CORE")
    path = FOLDER / "tokenizer.json"
    require(digest(path) == TOKENIZER)
    tok = Tokenizer.from_file(str(path))
    require(tok.truncation is None and tok.padding is None)
    with np.load(OUTPUT) as data:
        order, ranks = data["order"].tolist(), data["ranks"]
        require(tuple(data["methods"].tolist()) == ORIGINAL)
    require(order == [int(m["book"]) for m in catalog()] and ranks.shape[:2] == (100, 30))
    return tok, dict(zip(order, ranks, strict=True))


def check_one(meta, ranks, gold, tok):
    b = inputs(meta)
    verify_ranks(ranks, len(b.chunks), 30)
    idx = int(meta["book"])
    gold = sorted(gold, key=lambda r: hashlib.sha256(r["Question"].encode()).hexdigest())
    require([g["Question"] for g in gold] == b.questions)
    refs = [reference(r["Chunk Must Contain"]) for r in gold]
    require(len(refs) == 30)
    start = time.perf_counter()
    audit = hashlib.sha256()
    info = dict(book=idx, split=meta["split"])

    @lru_cache(maxsize=384)
    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    def decode(t):
        return tok.decode(t, skip_special_tokens=True)

    records = []
    checks = 0
    for j, ref in enumerate(refs):
        for method in METHODS:
            ids = ranks[j, ORIGINAL.index(method)]
            picked = ordered(b.chunks, ids)
            require(len(picked) == 20)
            prior = None
            last = dict(hit=0, piece=0, strict=0)
            for k, now in zip(WIDTHS, contexts(picked, encode, decode), strict=True):
                require(0 < now.tokens <= k)
                if j == 0 or now.cut or not now.extension(prior) or now.tokens < k:
                    other = direct(picked, encode, decode, k)
                    require(now == other)
                    checks += 1
                values = measure(ref, now, prior)
                changes = {name + "_lost": int(flag > values[name]) for name, flag in last.items()}
                record = dict(
                    **info,
                    q=j,
                    method=method,
                    width=k,
                    missing=int(not ref[2]),
                    empty=int(not bool(ref[1])),
                    under=int(now.tokens < k),
                    **values,
                    **changes,
                )
                records.append(record)
                audit.update(hashlib.sha256(now.text.encode()).digest())
                last = {key: values[key] for key in last}
                prior = now
    stats = encode.cache_info()
    encode.cache_clear()
    return records, dict(
        **info,
        contexts=len(records),
        independent=checks,
        encodes=stats.misses,
        reused=stats.hits,
        sha256=audit.hexdigest(),
        seconds=time.perf_counter() - start,
    )


def local(idx):
    return AREA / f"part{idx}.csv"


def get(kind):
    tok, ranks = config()
    AREA.mkdir(exist_ok=True, parents=True)
    base = catalog()
    books = base[:1] if kind == "pilot" else base
    require(kind in ("pilot", "capture") and not (RESULTS / "wisteria_record.csv").exists())
    total = time.perf_counter()
    logs = []
    last = None
    for m in books:
        i = int(m["book"])
        if m["split"] != last:
            truth = labels(m["split"])
            last = m["split"]
        temp = local(i).with_suffix(".part")
        path = local(i)
        receipt = path.with_suffix(".info")
        if kind == "capture" and receipt.exists():
            with receipt.open() as f:
                rows = list(csv.DictReader(f))
            require(len(rows) == 1 and rows[0]["data"] == digest(path))
            logs.append(rows[0])
            continue
        records, stats = check_one(m, ranks[i], truth[i], tok)
        print(
            len(logs) + 1,
            i,
            stats["contexts"],
            stats["independent"],
            stats["encodes"],
            round(stats["seconds"], 2),
            round(time.perf_counter() - total, 2),
            flush=True,
        )
        if kind == "pilot":
            return
        with temp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)
        temp.replace(path)
        stats["data"] = digest(path)
        with temp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=stats.keys())
            w.writeheader()
            w.writerow(stats)
        temp.replace(receipt)
        logs.append(stats)
    require(len(logs) == 100)
    write("wisteria_record", logs)


if __name__ == "__main__":
    get(sys.argv[1])
