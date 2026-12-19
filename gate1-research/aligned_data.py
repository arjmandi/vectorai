"""Obtain disjoint document collections without consulting their question files."""

import gzip
import hashlib
import json
import re

import numpy as np
from prose_data import ROOT, SIZE, tokenizer

from common import ZOOM, digest, save_json

SOURCES = ("RACE", "NewsQA")
N = 16
# Temporal opposites and pronouns provide transfer probes for lexical specificity.
PAIRS = (("now", "not"), ("before", "after"), ("he", "she"))


def source(name):
    return ZOOM / "tmp" / (name + ".jsonl.gz")


def collections(tok):
    seen = set()
    for name in SOURCES:
        with gzip.open(source(name), "rt") as f:
            assert json.loads(next(f))["header"]["dataset"] == name
            docs = []
            length = 0
            indices = []
            number = 0
            for i, line in enumerate(f):
                text = " ".join(json.loads(line)["context"].split())
                fingerprint = hashlib.sha256(text.casefold().encode()).digest()
                if not text or fingerprint in seen:
                    continue
                seen.add(fingerprint)
                count = len(tok.encode(text, add_special_tokens=False).ids)
                indices.append(i)
                docs.append(text)
                length += count
                if length >= SIZE:
                    joined = " ".join(docs)
                    a = tok.encode(joined, add_special_tokens=False)
                    assert length == len(a.ids)
                    yield name, number, indices, joined, a
                    number += 1
                    length = 0
                    docs, indices = [], []
                    if number == N:
                        break
            assert number == N


def aligned(tok, joined, a):
    offsets = a.offsets[:SIZE]
    raw = np.array(a.ids[:SIZE], dtype=np.int64)
    edit = raw.copy()
    changes = np.zeros(SIZE, dtype=int)
    lookup = {}
    for j, (left, r) in enumerate(PAIRS, 1):
        lookup[left] = (j, r)
        lookup[r] = (j, left)
    chunks = []
    k = 0
    for i, (left, r) in enumerate(offsets):
        v = joined[left:r].casefold()
        if v not in lookup:
            continue
        if (left and re.match(r"\w", joined[left - 1])) or re.match(r"\w", joined[r : r + 1]):
            continue
        j, alt = lookup[v]
        assert tok.token_to_id(v) == raw[i]
        chunks.extend([joined[k:left], alt])
        k = r
        edit[i] = tok.token_to_id(alt)
        changes[i] = j
    check = tok.encode("".join(chunks) + joined[k:], add_special_tokens=False)
    np.testing.assert_array_equal(edit, check.ids[:SIZE])
    np.testing.assert_array_equal(edit != raw, changes != 0)
    return (raw, edit), changes


def manifest():
    tok = tokenizer()
    rows = {}
    for name, n, indices, doc, _a in collections(tok):
        rows[f"{name}-{n:02}"] = dict(
            contexts=indices, sha256=hashlib.sha256(doc.encode()).hexdigest()
        )
    files = {name: digest(source(name)) for name in SOURCES}
    meta = dict(inputs=files, groups=rows)
    path = ROOT / "aligned-inputs.json"
    if path.exists():
        assert json.loads(path.read_text()) == meta
    else:
        save_json(path, meta)
    return meta


if __name__ == "__main__":
    data = manifest()
    print(
        "Fixed disjoint groups",
        len(data["groups"]),
        sum(len(x["contexts"]) for x in data["groups"].values()),
    )
