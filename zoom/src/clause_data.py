"""ContractNLI boundaries and finite-menu labels. Full text and supervision stay separate."""

import hashlib
import json
import re
import zipfile
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp" / "clauses"
RESULTS = ROOT / "results"
SHA = "e03fc77bbf8b53e2976a250e81d8a294bc3d5e5fb014521e477dee9340d6287b"
SIZES = {"train": 423, "dev": 61, "test": 123}
CLASSES = ("NotMentioned", "Entailment", "Contradiction")
CUE = re.compile(
    r"\b(?:except|exceptions?|unless|notwithstanding|however|provided|but|excepting|"
    r"other\s+than|subject\s+to|save\s+for|on\s+condition)\b",
    re.I,
)


def digest(s):
    return hashlib.sha256(" ".join(s.casefold().split()).encode()).hexdigest()


@lru_cache(maxsize=1)
def validated(path=CACHE / "source.zip"):
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("ContractNLI archive mismatch")
    return path


@dataclass
class Answers:
    tag: np.ndarray
    marked: np.ndarray


@dataclass
class Book:
    name: str
    keys: tuple
    claims: tuple
    identifiers: tuple
    text: tuple
    spans: tuple
    ptr: np.ndarray

    def __len__(self):
        return len(self.identifiers)

    @cached_property
    def rows(self):
        return tuple(slice(i, j) for i, j in zip(self.ptr[:-1], self.ptr[1:], strict=True))

    @cached_property
    def words(self):
        return np.array([max(1, len(s.split())) for s in self.spans], np.int64)

    @cached_property
    def cues(self):
        return np.array([bool(CUE.search(s)) for s in self.spans])

    def marks(self, *, release=False):
        if self.name == "test" and not release:
            raise ValueError("Test labels require explicit release")
        annotation = raw(self.name)["documents"]
        marked = np.zeros((self.ptr[-1], len(self.keys)), bool)
        tag = np.zeros((len(self), len(self.keys)), np.int8)
        for i, (d, row) in enumerate(zip(annotation, self.rows, strict=True)):
            assert d["id"] == self.identifiers[i] and len(d["annotation_sets"]) == 1
            targets = d["annotation_sets"][0]["annotations"]
            for j, q in enumerate(self.keys):
                a = targets[q]
                tag[i, j] = CLASSES.index(a["choice"])
                evidence = a["spans"]
                if any(k < 0 or k >= row.stop - row.start for k in evidence):
                    raise ValueError("Evidence outside document")
                marked[row, j][evidence] = True
                if bool(tag[i, j]) != bool(marked[row, j].any()):
                    raise ValueError("Unlabeled evidence or missing evidence")
        return Answers(tag, marked)


def raw(name):
    if name not in SIZES:
        raise ValueError("Unknown fold")
    with zipfile.ZipFile(validated()) as f:
        return json.loads(f.read(f"contract-nli/{name}.json"))


def read(name):
    a = raw(name)
    keys = tuple(sorted(a["labels"]))
    docs = a["documents"]
    assert len(keys) == 17 and len(docs) == SIZES[name]
    spans = []
    ptr = [0]
    for d in docs:
        prev = 0
        for start, end in d["spans"]:
            if not prev <= start < end <= len(d["text"]):
                raise ValueError("Span boundaries")
            spans.append(d["text"][start:end])
            prev = end
        assert ptr[-1] < len(spans)
        ptr.append(len(spans))
    return Book(
        name,
        keys,
        tuple(a["labels"][q]["hypothesis"] for q in keys),
        tuple(d["id"] for d in docs),
        tuple(d["text"] for d in docs),
        tuple(spans),
        np.array(ptr),
    )


@dataclass
class Pack:
    tokens: list
    start: list
    ends: list
    spans: list

    def __len__(self):
        return len(self.tokens)


def pack_row(ids, row, reverse=False, cap=320):
    """Greedy chunk boundaries. Direction affects grouping only, never token order."""
    if cap < 2 or cap > 512:
        raise ValueError("Context capacity")
    parts = []
    size = 1
    indices = range(row.start, row.stop)
    for i in reversed(indices) if reverse else indices:
        if not parts or size + 1 + len(ids[i]) > cap:
            parts.append([])
            size = 1
        parts[-1].append(i)
        size += len(ids[i]) + 1
    packs = []
    for group in reversed(parts) if reverse else parts:
        spans = sorted(group)
        x, start, ends = [101], [], []
        for j in spans:
            start.append(len(x))
            x.extend(ids[j])
            ends.append(len(x))
            x.append(102)
        assert len(x) <= 512
        packs.append(Pack(x, start, ends, spans))
    return packs


class Library:
    def __init__(self, book):
        from tokenizers import Tokenizer

        t = Tokenizer.from_file(str(CACHE.parent / "bge/tokenizer.json"))
        t.no_padding()
        t.no_truncation()
        assert [t.token_to_id(x) for x in ("[PAD]", "[CLS]", "[SEP]")] == [0, 101, 102]
        self.raw = [v.ids for v in t.encode_batch(book.spans, add_special_tokens=False)]
        self.ids = [y if len(y) <= 510 else y[:255] + y[-255:] for y in self.raw]
        self.book = book
        self.options = [(pack_row(self.ids, p), pack_row(self.ids, p, True)) for p in book.rows]

    def project(self, reverse=False, rng=None):
        out = []
        for pair in self.options:
            choice = int(reverse) if rng is None else int(rng.integers(2))
            out.extend(pair[choice])
        return out


def batches(views, maximum=1152, rng=None):
    if rng is not None:
        # Shuffle local lengths among nearby bins. Each bag stays within maximum padded size.
        order = rng.permutation(len(views))
        ordered = sorted((views[i] for i in order), key=lambda p: len(p) // 32)
    else:
        ordered = sorted(views, key=len)
    sets = []
    longest = 0
    for p in ordered:
        if len(p) > maximum:
            raise ValueError("Single pack exceeds capacity")
        if not sets or (len(sets[-1]) + 1) * max(longest, len(p)) > maximum:
            sets.append([])
            longest = 0
        sets[-1].append(p)
        longest = max(longest, len(p))
    if rng is not None:
        rng.shuffle(sets)
    return sets


def stack(parts):
    """Provide span, not document, gather indices. A whitespace-only row has mean at [SEP]."""
    m = max(map(len, parts))
    x = np.zeros((len(parts), m), np.int64)
    whole, head, tail, prev, ids = [], [], [], [], []
    for b, p in enumerate(parts):
        x[b, : len(p)] = p.tokens
        for j, (i, s, e) in enumerate(zip(p.spans, p.start, p.ends, strict=True)):
            head.append(b * m + s)
            tail.append(b * m + e)
            prev.append(j > 0)
            whole.extend(range(b * m + s, b * m + max(s + 1, e)))
            ids.append(i)
    count = np.maximum(np.subtract(tail, head), 1)
    return x, np.array(ids), np.array(prev), np.array(tail), np.array(whole), count
