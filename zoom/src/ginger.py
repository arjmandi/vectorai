"""TyDiQA-SelectP and TyDiQA-MinSpan. Keep source words in original UTF-8 coordinates."""

import csv
import re
from dataclasses import dataclass

import numpy as np

from .caraway import normalized, read
from .data import CACHE, RESULTS
from .guten import check
from .tulip import digest

HOME = CACHE / "ginger"
PIN = "da78f23f9119363459acbaf46bf89426ff26c259"
URL = f"https://huggingface.co/datasets/google-research-datasets/tydiqa/resolve/{PIN}/primary_task/validation-00000-of-00001.parquet"
FILE = HOME / "validation.parquet"
HASH = "2e9557a6ea4bfd65f381c64b91122c90554e4b00f86e15a8b4f1353be1c81510"
SIZE = 232035124
SOURCE = HOME / "source.bin"
GOLD = HOME / "labels.bin"
N = 1031
WORDS = re.compile(r"\S+")
TRIM_LEFT = "([{\u00ab\u201c\"'‘"
TRIM_RIGHT = ",.;:!?)}]\u00bb\u201d\"'’"


def public(key):
    with (RESULTS / ("ginger_" + key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def inventory():
    return public("source")[0]


def rows():
    return read(SOURCE, inventory()["source"])


def load_np(f, sha):
    check(digest(f) == sha)
    with np.load(f) as z:
        return dict(z)


@dataclass
class Source:
    raw: bytes
    start: np.ndarray
    stop: np.ndarray
    ids: dict
    passages: np.ndarray
    ranges: np.ndarray
    question: str
    title: str
    n: int

    @classmethod
    def make(cls, item, verify=False):
        check(set(item) == {"plaintext", "ranges", "title", "question", "id"})
        text = item["plaintext"]
        raw = text.encode()
        offsets = np.r_[0, np.cumsum([len(x.encode()) for x in text], dtype="i")]
        check(offsets[-1] == len(raw))
        words = [(v.group(), v.start(), v.end()) for v in WORDS.finditer(text)]
        units, a, b = zip(*words, strict=True)
        start = offsets[list(a)]
        stop = offsets[list(b)]
        original = np.asarray(item["ranges"], "i").reshape(-1, 2)
        lo, hi = original.T
        check(len(units) > 0 and (lo >= 0).all() and (hi <= len(raw)).all() and (hi > lo).all())
        left = stop.searchsorted(lo, side="right")
        right = start.searchsorted(hi)
        passages = np.column_stack([left, right, np.ones(len(lo), "i")]).astype("i")
        check((right > left).all() and len(set(zip(left, right, strict=True))) == len(passages))
        if verify:
            check(all(raw[x:y].decode() == w for x, y, w in zip(start, stop, units, strict=True)))
            for x, y in original:
                raw[x:y].decode()
        ids = dict(
            id=item["id"],
            question=item["question"],
            title=item["title"],
            tokens=list(units),
            candidates=passages.tolist(),
        )
        return cls(
            raw,
            start,
            stop,
            ids,
            passages,
            original,
            normalized(item["question"]),
            normalized(item["title"]),
            len(units),
        )

    def visible(self, a, b):
        check(0 <= a < b <= len(self.raw))
        i = int(self.stop.searchsorted(a, side="right"))
        j = int(self.start.searchsorted(b))
        return (i, j) if i < j else None

    def bytes(self, a, b, trim=False):
        check(0 <= a < b <= self.n)
        i, j = int(self.start[a]), int(self.stop[b - 1])
        if trim:
            text = self.raw[i:j].decode()
            result = text.lstrip(TRIM_LEFT).rstrip(TRIM_RIGHT)
            if result:
                offset = i + len(text[: len(text) - len(text.lstrip(TRIM_LEFT))].encode())
                return offset, offset + len(result.encode())
        return i, j

    def counts(self):
        lo, hi = self.ranges.T
        a, b = self.passages[:, :2].T
        return dict(
            n=1,
            words=self.n,
            bytes=len(self.raw),
            candidates=len(lo),
            split_left=int((self.start[a] < lo).sum()),
            split_right=int((self.stop[b - 1] > hi).sum()),
            adjusted=int(((self.start[a] != lo) | (self.stop[b - 1] != hi)).sum()),
        )
