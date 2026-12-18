"""The supplied full-page panel. Questions and sources are stored separately from labels."""

import csv
import hashlib
import re
import struct
import zlib

import orjson

from .data import CACHE, RESULTS
from .guten import check

BASE = CACHE / "caraway"
TEST = "validation"
TRAIN = "train"
PIN = "e8103d566bef4154c2c12b17c6095ec5275840cc"
PREFIX = (
    f"https://huggingface.co/datasets/google-research-datasets/natural_questions/resolve/{PIN}/"
)
OLD = "2ba8b2181b520f81b49d62c0e4a23819f33d5dec0e8cf4a623edcda0feb73530"


def normalized(t):
    return re.sub(r"[\W_]+", "", t.casefold())


def title_group(title):
    return int(hashlib.sha256(normalized(title).encode()).hexdigest()[:8], 16) % 4


def path(key, kind):
    check(kind in ("source", "gold") and re.fullmatch(r"(?:validation|train)-\d{5}", key))
    return BASE / (key + "-" + kind + ".bin")


def encode(f, row):
    data = orjson.dumps(row)
    buf = zlib.compress(data, level=3)
    f.write(struct.pack("<I", len(buf)))
    f.write(buf)
    return data


def decode(f):
    while True:
        size = f.read(4)
        if not size:
            return
        check(len(size) == 4)
        n = struct.unpack("<I", size)[0]
        block = f.read(n)
        check(len(block) == n)
        yield zlib.decompress(block)


def read(f, expected):
    sha = hashlib.sha256()
    with f.open("rb") as stream:
        for raw in decode(stream):
            sha.update(raw)
            yield orjson.loads(raw)
    check(sha.hexdigest() == expected)


def records(name):
    with (RESULTS / ("caraway_" + name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def inputs(row):
    return read(path(row["shard"], "source"), row["source"])


def original(row):
    """Keep the original token index for every visible word, including split tokens."""
    parts = []
    index = []
    for i, t in enumerate(row["tokens"]):
        if t is None:
            continue
        w = t.split()
        parts.extend(w)
        index.extend([i] * len(w))
    return parts, index


def pack(raw):
    doc = raw["document"]
    tokens = doc["tokens"]
    flags = tokens["is_html"]
    text = tokens["token"]
    check(len(text) == len(flags) > 0 and all(isinstance(t, str) for t in text))
    cs = raw["long_answer_candidates"]
    candidates = [
        (a, b, int(v))
        for a, b, v in zip(cs["start_token"], cs["end_token"], cs["top_level"], strict=True)
    ]
    check(all(0 <= a < b <= len(text) for a, b, _ in candidates))
    source = dict(
        id=raw["id"],
        title=doc["title"],
        question=raw["question"]["text"],
        tokens=[None if h else t for t, h in zip(text, flags, strict=True)],
        candidates=candidates,
    )
    # Copy the full annotations verbatim, but never include one in the source.
    gold = dict(id=raw["id"], annotations=raw["annotations"])
    return source, gold
