"""Prepare immutable requests from paired sources and keep target data out of the service."""

import hashlib
from dataclasses import replace

import orjson

from src.alter import DIR, records, source, verify
from src.twowiki import separated

CHECK = "b888eded4dd76f761c72d34b2c3cb330bc21ed725894fc7d2098c16b3afa8773"
MODEL = "73fd14ad7d08f3ef30eb25841c8f4ba89e91230f48159279233b37015ccb33fb"
ROOT = DIR / "quora"
VARIANTS = (
    "human_rewrite_1",
    "human_rewrite_2",
    "formality",
    "readability",
    "declarative",
    "imperative",
    "spelling_error",
    "grammar_error",
)
ORDER = ("edit", *VARIANTS)


def load():
    path = DIR / "jang.jsonl"
    verify(path, CHECK)
    rows = [orjson.loads(line) for line in path.read_bytes().splitlines()]
    if len({r["id"] for r in rows}) != len(rows) or len(rows) != 500:
        raise ValueError("Missing or duplicated origins")
    return rows


def aligned():
    requests = load()
    base = records("clean")
    edited = records("adver")
    ids = {x["_id"]: i for i, x in enumerate(base)}
    if len(ids) != len(base) or any(
        t["_id"] != x["_id"] for t, x in zip(base, edited, strict=True)
    ):
        raise ValueError("Alignment failure")
    for j, item in enumerate(requests):
        i = ids[item["id"]]
        yield j, i, item, base[i], edited[i]


def problems():
    # A random order with no group markers. Only the two inputs go to the reader.
    events = []
    for j, i, given, old, edited in aligned():
        first = separated(source(old))[0]
        for kind in ORDER:
            if kind == "edit":
                current = separated(source(edited))[0]
            elif given[kind]:
                current = replace(first, question=given[kind])
            else:
                continue
            key = hashlib.sha256(orjson.dumps((171239, j, kind))).digest()
            events.append((key, j, i, kind, first, current))
    events.sort()
    if len(events) != 3690 or len({v[0] for v in events}) != len(events):
        raise ValueError("Unexpected second turn")
    return events
