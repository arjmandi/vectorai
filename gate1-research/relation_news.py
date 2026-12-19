"""Shared conditional prior data, chosen without relation or comprehension answers."""

import hashlib
import json
from time import perf_counter as clock

import numpy as np
from relation_data import grouped
from surface_fit import DATA, ROOT, checked, encode, parts, rows, training

from common import save_json

SPEC = ROOT / "relation-news.json"
LENGTH = 262144


def words(txt):
    w = txt.casefold().split()
    for i in range(len(w) - 15):
        yield " ".join(w[i : i + 16])


def corpus(tok):
    start = clock()
    occupied = set()
    chunks = set()
    texts = set()

    def avoid(s, ids):
        occupied.update(parts(ids))
        chunks.update(words(s))
        texts.add(" ".join(s.casefold().split()))

    for docs in grouped(tok).values():
        for d in docs:
            avoid(d.text, d.ids)
    for r in rows("DROP"):
        avoid(r["context"], encode(tok, r["context"]))
    seen = set()
    duplicate = 0
    excluded = 0
    seq = []
    size = 0
    audit = []
    for r in rows("NewsQA"):
        text = r["context"]
        uid = hashlib.sha256(text.encode()).hexdigest()
        if uid in seen:
            duplicate += 1
            continue
        seen.add(uid)
        ids = encode(tok, text)
        if (
            " ".join(text.casefold().split()) in texts
            or not occupied.isdisjoint(parts(ids))
            or not chunks.isdisjoint(words(text))
        ):
            excluded += 1
            continue
        clip = ids[: LENGTH - size]
        seq.append(clip)
        audit.append(dict(sha256=uid, positions=len(clip)))
        size += len(clip)
        if size == LENGTH:
            break
    ids = np.concatenate(seq)
    assert len(ids) == LENGTH
    assert occupied.isdisjoint(parts(ids))
    original = training(tok)
    receipt = dict(
        source=DATA["NewsQA"],
        length=LENGTH,
        documents=len(audit),
        duplicate=duplicate,
        excluded=excluded,
        digest=hashlib.sha256(ids.tobytes()).hexdigest(),
        original_prefix=bool(np.array_equal(ids[: len(original)], original)),
        accepted=audit,
    )
    if SPEC.exists():
        assert receipt == json.loads(SPEC.read_text())
    else:
        save_json(SPEC, receipt)
    print(
        "news",
        len(ids),
        len(audit),
        duplicate,
        excluded,
        receipt["original_prefix"],
        round(clock() - start, 2),
        flush=True,
    )
    return ids


if __name__ == "__main__":
    corpus(checked())
