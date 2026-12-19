"""Frozen novel comparison. The prediction stages cannot open evidence annotations."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
from tokenizers import Tokenizer

from .data import CACHE

SLUG = "BAAI/bge-large-en"
VERSION = "abe7d9d814b775ca171121fb03f394dc42974275"
PIN = {
    "config.json": (720, "f09ed2cdd68e57bf7e1bfa9ef7e8aa31e21211933d5cfb3f083300bdfd65ac11"),
    "tokenizer.json": (711396, "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
    "vocab.txt": (231508, "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"),
    "model.safetensors": (
        1340616616,
        "37136ad03a0da3ea220bc31850c5b49f39d56fa0d99ebd48887d0c9bb60ad5d1",
    ),
}
BGE = CACHE / "novel_bge"
WORK = CACHE / "novel_controls"
VOLUMES = CACHE / "hop" / "volumes"
TEST = tuple(range(24, 44))
PREFIX = "Represent this sentence for searching relevant passages: "
CAPS = {"short": (48, 112, 224), "long": (128, 512, 1024, 4096)}
CHUNK = 350
PARAGRAPH = 510
TOP = 7


def check(ok, *message):
    if not ok:
        raise ValueError(message or "Invalid novel comparison")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_file(path, name):
    n, d = PIN[name]
    check(path.stat().st_size == n and sha(path) == d, name)


def tokenizer():
    for name in PIN:
        if name != "model.safetensors":
            check_file(BGE / name, name)
    codec = Tokenizer.from_file(str(BGE / "tokenizer.json"))
    codec.no_truncation()
    codec.no_padding()
    check([codec.token_to_id(t) for t in ("[PAD]", "[CLS]", "[SEP]")] == [0, 101, 102])
    return codec


def public(b):
    check(b in TEST)
    file = VOLUMES / f"source-{b}.json"
    record = json.loads(file.read_bytes())
    return record["docs"], record["questions"]


def stamp(data):
    digest = hashlib.sha256()
    for k in sorted(data):
        a = np.asarray(data[k])
        check(not a.dtype.hasobject)
        digest.update(repr((k, a.dtype.str, a.shape)).encode() + b"\n")
        digest.update(a.tobytes())
    return digest.hexdigest()


def segments(ends, cap):
    """Partition each interval individually. Parts never cross the parent boundaries."""
    check(
        ends.ndim == 1 and ends[0] == 0 and len(ends) >= 2 and cap > 0 and (np.diff(ends) > 0).all()
    )
    start = np.concatenate(
        [np.arange(i, j, cap, dtype=np.int32) for i, j in zip(ends[:-1], ends[1:], strict=True)]
    )
    ptr = np.searchsorted(start, ends)
    stop = np.r_[start, ends[-1]].astype("i")
    check(np.array_equal(stop[ptr], ends) and np.max(np.diff(stop)) <= cap)
    return stop, ptr.astype("i")


def question(codec, text, prompted):
    tokens = codec.encode((PREFIX if prompted else "") + text, add_special_tokens=False).ids
    check(0 < len(tokens) <= PARAGRAPH)
    return np.array([101, *tokens, 102], dtype="i")


@dataclass(frozen=True)
class Edition:
    book: int
    words: np.ndarray
    tokens: np.ndarray
    positions: np.ndarray
    blocks: np.ndarray
    parts: np.ndarray
    ptr: np.ndarray
    queries: list

    def rows(self, kind):
        if kind == "questions":
            return self.queries
        check(kind in ("blocks", "paragraphs"))
        p = self.blocks if kind == "blocks" else self.parts
        return [
            np.r_[np.int32(101), self.tokens[a:b], np.int32(102)]
            for a, b in zip(p[:-1], p[1:], strict=True)
        ]

    @property
    def digest(self):
        return stamp(
            dict(
                book=self.book,
                words=self.words,
                tokens=self.tokens,
                positions=self.positions,
                blocks=self.blocks,
                parts=self.parts,
                ptr=self.ptr,
                queries=np.concatenate(self.queries),
                query_lengths=np.array(list(map(len, self.queries))),
            )
        )


def edition(b, codec, docs=None, questions=None, verify=True):
    if docs is None:
        docs, questions = public(b)
    check(docs and questions)
    words = np.array([len(t.split()) for t in docs], dtype="i")
    encoded = [
        np.asarray(r.ids, dtype="i") for r in codec.encode_batch(docs, add_special_tokens=False)
    ]
    positions = np.cumsum([0, *map(len, encoded)], dtype="i")
    check((words > 0).all() and (np.diff(positions) > 0).all())
    tokens = np.concatenate(encoded)
    if verify:
        whole = codec.encode("\n\n".join(docs), add_special_tokens=False).ids
        check(np.array_equal(whole, tokens), "segment split changes tokens", b)
    blocks, _ = segments(np.asarray([0, len(tokens)]), CHUNK)
    parts, ptr = segments(positions, PARAGRAPH)
    queries = [question(codec, x, flag) for flag in (True, False) for x in questions]
    return Edition(b, words, tokens, positions, blocks, parts, ptr, queries)


def batches(data, batch=12, quantum=8):
    check(batch >= 1 and quantum >= 1 and 512 % quantum == 0 and len(data))
    n = np.asarray([len(x) for x in data])
    check(n.min() >= 3 and n.max() <= 512)
    order = np.argsort(n, kind="stable")
    for start in range(0, len(n), batch):
        ids = order[start : start + batch]
        width = ((n[ids[-1]] + quantum - 1) // quantum) * quantum
        out = np.zeros((len(ids), width), dtype="i")
        for a, k in enumerate(ids):
            out[a, : n[k]] = data[k]
        yield ids, out, np.arange(width) < n[ids, None]
