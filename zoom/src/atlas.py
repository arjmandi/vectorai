"""Portable book reader. Only the optional write command imports learned models."""

import argparse
import hashlib
import json
import math
import re
import zlib
from bisect import bisect_right
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

MAGIC = b"vectorai-book-1\n"
MAX_SIZE = 128 * 1024 * 1024


def digest(b):
    return hashlib.sha256(b).hexdigest()


def check_limit(n):
    if type(n) is not int or n < 0:
        raise ValueError("A word limit must be a nonnegative integer")
    return n


class Index:
    """Store the threshold needed for each transaction in one branch."""

    def __init__(self, a, b, cost, key):
        self.items = sorted(range(a, b), key=key)
        self.stops = [0]
        self.words = [0]
        self.last = []
        for mark, g in groupby(self.items, key):
            self.last.append(mark)
            charge = 0
            j = self.stops[-1]
            for i in g:
                charge += cost[i]
                j += 1
            self.words.append(self.words[-1] + charge)
            self.stops.append(j)

    def cut(self, n):
        return bisect_right(self.words, check_limit(n)) - 1


@dataclass
class Atlas:
    text: str
    title: str
    edition: str
    sections: list
    cost: list
    ranks: list
    rates: list
    recipe: str

    def __post_init__(self):
        if not all(isinstance(s, str) for s in (self.text, self.title, self.recipe)):
            raise ValueError("Unsupported metadata")
        if self.edition != digest(self.text.encode()):
            raise ValueError("Mismatched edition")
        n = len(self.cost)
        if (
            not n
            or len(self.ranks) != n
            or len(self.rates) != n
            or not all(type(c) is int and c > 0 for c in self.cost)
            or not all(type(r) is int and 0 <= r < n for r in self.ranks)
            or not all(type(v) in (float, int) and 0 <= v < math.inf for v in self.rates)
            or len(set(self.ranks)) != max(self.ranks) + 1
        ):
            raise ValueError("Invalid book order")
        start = 0
        self.bounds = [(0, n)]
        owner = {}
        for j, (name, end, supplied) in enumerate(self.sections, 1):
            if (
                not isinstance(name, str)
                or type(end) is not int
                or not start < end <= n
                or type(supplied) is not bool
            ):
                raise ValueError("Invalid chapter")
            for i in range(start, end):
                r = self.ranks[i]
                if owner.setdefault(r, (j, self.rates[i])) != (j, self.rates[i]):
                    raise ValueError("A transaction must share one chapter and price")
            self.bounds.append((start, end))
            start = end
        if start != n:
            raise ValueError("Missing chapters")
        self.spans = []
        words = re.finditer(r"\S+", self.text)
        for c in self.cost:
            first = last = next(words, None)
            for _ in range(1, c):
                last = next(words, None)
                if last is None:
                    break
            if first is None or last is None:
                raise ValueError("Truncated text")
            self.spans.append((first.start(), last.end()))
        if next(words, None) is not None:
            raise ValueError("Unexpected trailing words")
        self._indices = {}

    def index(self, chapter=0, order="arranged"):
        if type(chapter) is not int or not 0 <= chapter < len(self.bounds):
            raise ValueError("Use 0 for the book or a chapter number listed in the contents")
        if order not in ("arranged", "price"):
            raise ValueError("Use arranged or price order")
        if (chapter, order) not in self._indices:
            a, b = self.bounds[chapter]
            key = self.ranks.__getitem__ if order == "arranged" else lambda i: -self.rates[i]
            self._indices[chapter, order] = Index(a, b, self.cost, key)
        return self._indices[chapter, order]

    def contents(self):
        return dict(
            edition=self.edition,
            title=self.title,
            recipe=self.recipe,
            words=sum(self.cost),
            sentences=len(self.cost),
            chapters=[
                dict(
                    chapter=j,
                    name=row[0],
                    supplied=row[2],
                    sentences=b - a,
                    words=sum(self.cost[a:b]),
                    start=self.spans[a][0],
                    end=self.spans[b - 1][1],
                )
                for j, (row, (a, b)) in enumerate(
                    zip(self.sections, self.bounds[1:], strict=True), 1
                )
            ],
        )

    def excerpts(self, ids):
        if not ids:
            return []
        runs = []
        a = b = ids[0]
        for j in [*ids[1:], -1]:
            if j != b + 1:
                s, t = self.spans[a][0], self.spans[b][1]
                if a == 0 and b == len(self.cost) - 1:
                    s, t = 0, len(self.text)
                runs.append(dict(start=s, end=t, first=a, stop=b + 1, text=self.text[s:t]))
                a = j
            b = j
        return runs

    def peak(self, order="arranged", supplied_only=False):
        """Largest exposure inside a single chapter after each book transaction."""
        ix = self.index(0, order)
        if not hasattr(ix, "peaks"):
            ix.peaks = {}
        if supplied_only not in ix.peaks:
            bound = [end for _, end, _ in self.sections]
            use = [0] * len(bound)
            high = [0]
            for a, b in zip(ix.stops[:-1], ix.stops[1:], strict=True):
                maximum = high[-1]
                for j in ix.items[a:b]:
                    h = bisect_right(bound, j)
                    if supplied_only and not self.sections[h][-1]:
                        continue
                    use[h] += self.cost[j]
                    maximum = max(maximum, use[h])
                high.append(maximum)
            ix.peaks[supplied_only] = high
        return ix.peaks[supplied_only]

    def open(
        self, words, chapter=0, book_words=None, order="arranged", protect=None, supplied_only=False
    ):
        """Pin the projection of an optional book view. Expose any necessary overrun."""
        ix = self.index(chapter, order)
        k = ix.cut(words)
        inherit = 0
        if protect is not None:
            if chapter and book_words is None:
                raise ValueError("Protect a parent book view before entering a chapter")
            admissible = bisect_right(self.peak(order, supplied_only), check_limit(protect)) - 1
            if not chapter:
                k = min(admissible, k)
        if book_words is not None:
            if not chapter:
                raise ValueError("A pinned book view requires a chapter")
            parent = self.index(0, order)
            p = parent.cut(book_words)
            if protect is not None:
                p = min(p, admissible)
            if p:
                inherit = bisect_right(ix.last, parent.last[p - 1])
        used = max(k, inherit)
        ids = sorted(ix.items[: ix.stops[used]])
        return dict(
            edition=self.edition,
            title=self.title,
            chapter=chapter,
            heading=self.sections[chapter - 1][0] if chapter else self.title,
            order=order,
            limit=words,
            book_limit=book_words,
            protect=protect,
            supplied_only=supplied_only,
            inherited=ix.words[inherit],
            words=ix.words[used],
            overrun=max(0, ix.words[used] - words),
            next_limit=ix.words[used + 1] if used < len(ix.last) else None,
            next_chapter_limit=self.peak(order, supplied_only)[used + 1]
            if not chapter and used < len(ix.last) and protect is not None
            else None,
            sentences=ids,
            excerpts=self.excerpts(ids),
        )

    def pack(self):
        record = {
            k: getattr(self, k)
            for k in ("edition", "title", "text", "sections", "cost", "ranks", "rates", "recipe")
        }
        raw = json.dumps(
            record, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode()
        if len(raw) >= MAX_SIZE:
            raise ValueError("Record too large")
        return MAGIC + hashlib.sha256(raw).digest() + zlib.compress(raw, 9)

    @classmethod
    def unpack(cls, data):
        if not data.startswith(MAGIC):
            raise ValueError("Unknown format")
        i = len(MAGIC)
        try:
            dec = zlib.decompressobj()
            raw = dec.decompress(data[i + 32 :], MAX_SIZE)
            if (
                not dec.eof
                or dec.unused_data
                or dec.unconsumed_tail
                or len(raw) >= MAX_SIZE
                or hashlib.sha256(raw).digest() != data[i : i + 32]
            ):
                raise ValueError("Corrupt or oversized book")
            return cls(**json.loads(raw))
        except (zlib.error, KeyError, TypeError, AttributeError) as err:
            raise ValueError("Invalid book") from err


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    show = sub.add_parser("open")
    show.add_argument("archive", type=Path)
    show.add_argument("--chapter", type=int, default=0)
    show.add_argument("--words", type=int, default=256)
    show.add_argument("--book-words", type=int)
    show.add_argument("--protect", type=int, help="Limit chapter exposure in the book view")
    show.add_argument(
        "--supplied-only",
        action="store_true",
        help="Exclude unlabelled gaps from the protection limit",
    )
    show.add_argument("--order", choices=["arranged", "price"], default="arranged")
    sub.add_parser("toc").add_argument("archive", type=Path)
    build = sub.add_parser("write")
    source = build.add_mutually_exclusive_group(required=True)
    source.add_argument("--alice", action="store_true")
    source.add_argument("--input", type=Path)
    build.add_argument("--title")
    build.add_argument(
        "--writer",
        choices=("source", "order"),
        default="order",
        help="Choose source for a new book without fitted model files, order for the trained study",
    )
    build.add_argument("--promise", action="store_true", help="Plan book views for focused reading")
    build.add_argument(
        "--supplied-only", action="store_true", help="Plan protection for named chapters only"
    )
    build.add_argument("--chapters", type=Path, help='JSON [[startWord,endWord,"Title"], ...]')
    build.add_argument("archive", type=Path)
    args = parser.parse_args()
    if args.action == "write":
        from .story_compile import Compiler, alice

        if args.alice:
            if args.chapters:
                parser.error("Alice already supplies its chapter boundaries")
            text, parts, caption = alice()
        else:
            text = args.input.read_bytes().decode("utf-8")
            parts = json.loads(args.chapters.read_bytes()) if args.chapters else []
            caption = args.input.stem
        obj = Compiler(
            mode=args.writer,
            promise=args.promise or args.supplied_only,
            supplied_only=args.supplied_only,
        ).encode(text, parts, args.title or caption)
        blob = obj.pack()
        if any(f and f.resolve() == args.archive.resolve() for f in (args.input, args.chapters)):
            parser.error("Use a separate output file")
        args.archive.write_bytes(blob)
        result = dict(obj.contents(), bytes=len(blob))
    else:
        obj = Atlas.unpack(args.archive.read_bytes())
        result = (
            obj.contents()
            if args.action == "toc"
            else obj.open(
                args.words,
                args.chapter,
                args.book_words,
                args.order,
                args.protect,
                args.supplied_only,
            )
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
