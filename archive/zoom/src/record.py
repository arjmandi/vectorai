"""Portable text, word prices and quotation coordinates. Opening uses only Python."""

import argparse
import hashlib
import json
import re
import zlib
from bisect import bisect_right
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

MAGIC = b"vectorai-source-view-1\n"
NAMES = ("highlights", "detail", "sentences", "source")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compact(x):
    return json.dumps(
        x, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


@dataclass
class Record:
    source: str
    title: str
    ranks: list
    breaks: list
    ends: list
    marked: list
    meta: dict

    def __post_init__(self):
        if not isinstance(self.source, str) or not isinstance(self.title, str):
            raise ValueError("Invalid source or title")
        self.spans = [m.span() for m in re.finditer(r"\S+", self.source)]
        n = len(self.spans)
        if (
            not n
            or len(self.ranks) != n
            or len(self.breaks) != 4
            or not self.ends
            or not all(
                type(v) is int
                for group in [self.ranks, self.breaks, self.ends, self.marked]
                for v in group
            )
            or not (1 <= max(self.ranks) <= n)
            or self.breaks[-1] != max(self.ranks)
            or self.breaks[0] < 0
            or sorted(self.breaks) != self.breaks
            or self.ends[-1] != n
            or self.ends[0] < 1
            or self.ends != sorted(set(self.ends))
            or self.marked != sorted(set(self.marked))
            or any(i < 0 or i >= n for i in self.marked)
        ):
            raise ValueError("Invalid word intervals or prices")
        buckets = [[] for _ in range(max(self.ranks))]
        for i, k in enumerate(self.ranks):
            if k < 1:
                raise ValueError("Missing address")
            buckets[k - 1].append(i)
        if not all(buckets):
            raise ValueError("Nonconsecutive release groups")
        total = 0
        self.cumulative = [0]
        self.order = []
        for block in buckets:
            total += len(block)
            self.cumulative.append(total)
            self.order.extend(block)
        self.edition = digest(self.source.encode())
        if self.meta.get("edition") != self.edition:
            raise ValueError("Wrong source version")
        self.counts = [self.cumulative[b] for b in self.breaks]
        a = 0
        labels = set(self.marked)
        for end in self.ends:
            first = min(self.ranks[a:end])
            if any(self.ranks[k] != first for k in range(a, end) if k in labels):
                raise ValueError("A marked qualifier would be hidden")
            a = end

    def pack(self):
        raw = compact(
            dict(
                source=self.source,
                title=self.title,
                ranks=self.ranks,
                breaks=self.breaks,
                ends=self.ends,
                marked=self.marked,
                meta=self.meta,
            )
        )
        return MAGIC + hashlib.sha256(raw).digest() + zlib.compress(raw, 9)

    @classmethod
    def unpack(cls, data):
        if not data.startswith(MAGIC):
            raise ValueError("Unknown format")
        j = len(MAGIC)
        try:
            dec = zlib.decompressobj()
            raw = dec.decompress(data[j + 32 :], 128 * 1024 * 1024)
            if (
                not dec.eof
                or dec.unused_data
                or dec.unconsumed_tail
                or hashlib.sha256(raw).digest() != data[j : j + 32]
            ):
                raise ValueError("Damaged or oversized record")
            return cls(**json.loads(raw))
        except (zlib.error, TypeError, AttributeError, KeyError) as err:
            raise ValueError("Invalid file") from err

    def open(self, *, level=None, words=None):
        if (level is None) == (words is None):
            raise ValueError("Choose a level or a spending limit")
        if level is not None:
            if level not in NAMES:
                raise ValueError("Unknown detail level")
            words = self.counts[NAMES.index(level)]
        if type(words) is not int or words < 0:
            raise ValueError("Invalid word limit")
        idx = bisect_right(self.cumulative, words) - 1
        size = self.cumulative[idx]
        visible = sorted(self.order[:size])
        parts = []
        for _, run in groupby(enumerate(visible), key=lambda pair: pair[1] - pair[0]):
            positions = [q[1] for q in run]
            start = self.spans[positions[0]][0]
            stop = self.spans[positions[-1]][1]
            if size == len(self.order):
                start, stop = 0, len(self.source)
            parts.append(dict(start=start, end=stop, text=self.source[start:stop]))
        return dict(
            edition=self.edition,
            title=self.title,
            level=level,
            limit=words,
            shown=size,
            next=self.cumulative[idx + 1] if idx + 1 < len(self.cumulative) else None,
            parts=parts,
        )

    def verify(self, source):
        if digest(source.encode()) != self.edition:
            raise ValueError("Wrong source version")
        for words in self.counts:
            result = self.open(words=words)
            assert all(p["text"] == source[p["start"] : p["end"]] for p in result["parts"])
        if self.open(level="source")["parts"][0]["text"] != source:
            raise ArithmeticError("Incomplete final source")
        return dict(
            edition=self.edition,
            levels=dict(zip(NAMES, self.counts, strict=True)),
            blocks=len(self.cumulative) - 1,
            qualifiers=len(self.marked),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    tasks = p.add_subparsers(dest="action", required=True)
    write = tasks.add_parser("write")
    write.add_argument("input", type=Path)
    write.add_argument("record", type=Path)
    write.add_argument("--title")
    write.add_argument("--model", choices=["graph", "direct"], default="graph")
    write.add_argument("--extended", action="store_true")
    write.add_argument("--threads", type=int, default=2)
    read = tasks.add_parser("open")
    read.add_argument("record", type=Path)
    choice = read.add_mutually_exclusive_group(required=True)
    choice.add_argument("--level", choices=NAMES)
    choice.add_argument("--words", type=int)
    check = tasks.add_parser("verify")
    check.add_argument("record", type=Path)
    check.add_argument("input", type=Path)
    opt = p.parse_args()
    if opt.action == "write":
        from .writer import Writer

        if opt.input.resolve() == opt.record.resolve():
            raise ValueError("Use a separate output file")
        text = opt.input.read_bytes().decode("utf-8")
        writer = Writer(opt.model, opt.threads)
        doc = writer.build(text, opt.title or opt.input.stem, opt.extended)
        raw = doc.pack()
        answer = Record.unpack(raw).verify(text)
        opt.record.write_bytes(raw)
        answer.update(file_bytes=len(raw), source_bytes=len(text.encode()))
    else:
        doc = Record.unpack(opt.record.read_bytes())
        if opt.action == "open":
            answer = doc.open(words=opt.words, level=opt.level)
        else:
            answer = doc.verify(opt.input.read_bytes().decode("utf-8"))
    print(json.dumps(answer, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
