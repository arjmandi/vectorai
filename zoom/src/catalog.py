"""A compiled chapter index and a contiguous, expandable passage with exact source offsets."""

import argparse
import hashlib
import json
import math
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from .atlas import MAX_SIZE, Atlas, digest
from .region import Interval

MAGIC = b"vectorai-address-1\n"
TOKEN = re.compile(r"[a-zA-Z0-9]+")


def bind(book):
    # A change in the text, segmentation, recipe or prices invalidates the search sidecar.
    src = dict(
        source=book.edition,
        sections=book.sections,
        cost=book.cost,
        ranks=book.ranks,
        rates=book.rates,
        recipe=book.recipe,
    )
    return digest(json.dumps(src, allow_nan=False, sort_keys=True, separators=(",", ":")).encode())


def surfaces(text):
    return [s.lower() for s in TOKEN.findall(text) if len(s) > 1]


def compile_index(book, model=None, supplied_only=False, source=False):
    """Use a learned scale or, for the open writer, a direct vector norm."""
    from .corroborate import stem
    from .story_signals import STOP

    source = source or book.recipe.split("/")[:2] == ["story-1", "source"]
    if source and model is not None:
        raise ValueError("The source index cannot use a trained model")
    parts = book.contents()["chapters"]
    parts = [p for p in parts if not supplied_only or p["supplied"]]
    if not parts:
        raise ValueError("This book has no supplied chapters")
    if source:
        coefficient = [1.0] * len(parts)
    elif len(parts) > 1:
        import numpy as np

        from experiments.address_data import Estimate

        from .landmarks import Dictionary
        from .surprise import Chosen

        paragraphs = [book.text[k["start"] : k["end"]] for k in parts]
        d = Dictionary.build(paragraphs)
        w = Chosen(d, (model or Estimate())(d))
        weight = w.weight("lift")
        variance = np.bincount(d.doc, weight**2 * w.q * (1.0 - w.q), minlength=len(paragraphs))
        coefficient = np.maximum(variance, 1.0e-16) ** (-0.5)
    else:
        coefficient = [1.0]
    scales = [0.0] * len(book.sections)
    active = set()
    for p, value in zip(parts, coefficient, strict=True):
        scales[p["chapter"] - 1] = float(value)
        a, b = book.bounds[p["chapter"]]
        active.update(range(a, b))
    forms = defaultdict(set)
    locations = defaultdict(list)
    stop = set()
    for i, (a, b) in enumerate(book.spans):
        if i not in active:
            continue
        counts = Counter()
        for word in surfaces(book.text[a:b]):
            key = stem(word)
            if word in STOP:
                stop.add(key)
            forms[key].add(word)
            counts[key] += 1
        for key, amount in counts.items():
            locations[key].append([i, amount])
    rows = [[key, key in stop, sorted(forms[key]), locations[key]] for key in sorted(forms)]
    if source:
        squared = [0.0] * len(scales)
        owner = [j for j, (a, b) in enumerate(book.bounds[1:]) for _ in range(a, b)]
        for _, _, _, locs in rows:
            chapter_tf = Counter()
            for i, count in locs:
                chapter_tf[owner[i]] += count
            for j, tf in chapter_tf.items():
                squared[j] += (1 + math.log(tf)) ** 2
        scales = [a / max(1.0, math.sqrt(b)) for a, b in zip(scales, squared, strict=True)]
    return dict(bound=bind(book), scale=scales, words=rows)


def pack(state):
    raw = json.dumps(state, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
    if len(raw) >= MAX_SIZE:
        raise ValueError("Address index is too large")
    return MAGIC + hashlib.sha256(raw).digest() + zlib.compress(raw, 9)


def unpack(blob):
    if not blob.startswith(MAGIC):
        raise ValueError("Unknown index format")
    i = len(MAGIC)
    try:
        stream = zlib.decompressobj()
        raw = stream.decompress(blob[i + 32 :], MAX_SIZE)
        if (
            not stream.eof
            or stream.unused_data
            or stream.unconsumed_tail
            or len(raw) >= MAX_SIZE
            or hashlib.sha256(raw).digest() != blob[i : i + 32]
        ):
            raise ValueError("Corrupt or oversized index")
        return json.loads(raw)
    except (zlib.error, UnicodeError, json.JSONDecodeError) as err:
        raise ValueError("Invalid address index") from err


class Catalog:
    def __init__(self, book, state):
        if not isinstance(state, dict) or state.get("bound") != bind(book):
            raise ValueError("This index belongs to a different edition or reading plan")
        self.book = book
        self.offline = state.get("offline", False)
        self.step = state.get("step", 0.0)
        self.mapping = None
        self.scale = state.get("scale")
        chapters = len(book.sections)
        if (
            not isinstance(self.scale, list)
            or len(self.scale) != chapters
            or not all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in self.scale)
            or not any(self.scale)
        ):
            raise ValueError("Invalid chapter scales")
        owner = [j for j, (a, b) in enumerate(book.bounds[1:], 1) for _ in range(a, b)]
        chapters = sum(v > 0 for v in self.scale)
        self.forms = {}
        self.stop = set()
        self.addr = {}
        self.chapters = {}
        self.idf = {}
        if not isinstance(state.get("words"), list):
            raise ValueError("Expected term records")
        for record in state["words"]:
            if not isinstance(record, list) or len(record) != 4:
                raise ValueError("Invalid term record")
            key, stop, forms, locs = record
            if (
                not isinstance(key, str)
                or not key
                or key in self.addr
                or type(stop) is not bool
                or not isinstance(forms, list)
                or not forms
                or not isinstance(locs, list)
                or not locs
            ):
                raise ValueError("Expected a unique term and its occurrences")
            if stop:
                self.stop.add(key)
            for s in forms:
                if not isinstance(s, str) or s in self.forms or not TOKEN.fullmatch(s):
                    raise ValueError("Invalid surface vocabulary")
                self.forms[s] = key
            units = defaultdict(list)
            freq = Counter()
            last = -1
            for item in locs:
                if not isinstance(item, list) or len(item) != 2:
                    raise ValueError("Invalid location")
                i, tf = item
                if (
                    type(i) is not int
                    or type(tf) is not int
                    or not last < i < len(owner)
                    or tf < 1
                    or self.scale[owner[i] - 1] == 0
                ):
                    raise ValueError("Invalid posting")
                last = i
                units[owner[i]].append((i, tf))
                freq[owner[i]] += tf
            self.addr[key] = dict(units)
            self.idf[key] = 0.25 + math.log((chapters + 1) / (len(freq) + 1))
            self.chapters[key] = [
                (j, self.idf[key] * (1 + math.log(f)) * self.scale[j - 1]) for j, f in freq.items()
            ]

    @classmethod
    def load(cls, archive, index):
        return cls.decode(Atlas.unpack(Path(archive).read_bytes()), Path(index).read_bytes())

    @classmethod
    def decode(cls, book, blob):
        if blob.startswith(MAGIC):
            return cls(book, unpack(blob))
        from .pocket import unpack_small

        return cls(book, unpack_small(book, blob))

    def keys(self, query, stem_all=False):
        if not isinstance(query, str):
            raise ValueError("Expected a search string")
        if stem_all:
            from .corroborate import stem

            words = [stem(s) for s in surfaces(query)]
            if self.offline:
                if self.mapping is None:
                    self.mapping = {stem(s): k for s, k in self.forms.items()}
                words = [self.mapping.get(w) for w in words]
        else:
            words = [self.forms.get(s) for s in surfaces(query)]
        return Counter(w for w in words if w in self.chapters)

    def scores(self, terms):
        value = [0.0] * len(self.scale)
        for key, count in terms.items():
            q = 1.0 + math.log(count)
            for j, weight in self.chapters[key]:
                value[j - 1] += q * weight
        return value

    def search(self, query, stem_all=False):
        terms = self.keys(query, stem_all)
        if not any(w not in self.stop for w in terms):
            return []
        values = self.scores(terms)
        rows = [
            dict(chapter=i + 1, name=self.book.sections[i][0], score=values[i])
            for i in sorted(range(len(values)), key=lambda i: -values[i])
            if values[i] > 0 and any(w not in self.stop and i + 1 in self.addr[w] for w in terms)
        ]
        if rows:
            rival = rows[1]["score"] if len(rows) > 1 else 0.0
            rows[0]["scale_certified"] = (
                not self.step
                or rival == 0.0
                or math.log(rows[0]["score"]) - math.log(rival) > self.step + 1.0e-10
            )
        return rows

    def plan(self, query, chapter=None, stem_all=False):
        result = self.search(query, stem_all)
        if not result:
            raise ValueError(
                "No matching content words. Try names or distinctive phrases in the book."
            )
        if chapter is None:
            chapter = result[0]["chapter"]
        if type(chapter) is not int or chapter not in {r["chapter"] for r in result}:
            raise ValueError("No content match in the requested chapter")
        terms = self.keys(query, stem_all)
        lo, hi = self.book.bounds[chapter]
        raw = defaultdict(float)
        weights = {}
        for w, count in terms.items():
            if w in self.stop or chapter not in self.addr[w]:
                continue
            hits = self.addr[w][chapter]
            wgt = (
                (1.0 + math.log(count))
                * self.idf[w]
                * (0.5 + math.log((hi - lo + 1) / (len(hits) + 1)))
            )
            weights[w] = wgt
            for i, tf in hits:
                raw[i] += wgt * (1.0 + math.log(tf))
        anchor = max(raw, key=lambda i: (raw[i] / (10.0 + self.book.cost[i]) ** 0.5, -i))
        a, b = self.book.spans[anchor]
        offset = max(
            (
                (max((weights.get(self.forms[s], 0.0) for s in surfaces(w)), default=0.0), -j)
                for j, w in enumerate(self.book.text[a:b].split())
            )
        )
        gain = defaultdict(float)
        peak = max(self.book.rates[lo:hi]) or 1.0
        for i in range(lo, hi):
            gain[i] = (
                raw.get(i, 0.0)
                + (0.2 + self.book.rates[i] / peak) / (1.0 + abs(i - anchor)) ** 0.35
            )
        # The region only accesses one chapter of this sequence.
        return Interval(
            self.book, chapter, anchor, -offset[1], ChapterGains(len(self.book.cost), gain)
        )


class ChapterGains:
    def __init__(self, count, values):
        self.count = count
        self.values = values

    def __getitem__(self, k):
        return self.values.get(k, 0.0)

    def __len__(self):
        return self.count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="action", required=True)
    for name in ("write", "search"):
        p = tasks.add_parser(name)
        p.add_argument("archive", type=Path)
        p.add_argument("index", type=Path)
        if name == "write":
            p.add_argument("--format", choices=("full", "offline", "scales"), default="full")
            p.add_argument(
                "--source-only",
                action="store_true",
                help="Normalize by word counts without model weights",
            )
            p.add_argument(
                "--supplied-only",
                action="store_true",
                help="Index only the chapters explicitly marked by the writer",
            )
    p.add_argument("query")
    p.add_argument("--chapter", type=int)
    p.add_argument("--words", type=int, nargs="+", default=[24, 64, 160])
    p.add_argument("--whole", action="store_true", help="Wait for a complete price block")
    p.add_argument(
        "--stem-all",
        action="store_true",
        help="Stem novel spellings with the optional NLTK installation",
    )
    args = parser.parse_args()
    try:
        if args.action == "write":
            if args.archive.resolve() == args.index.resolve():
                raise ValueError("Supply a separate index file")
            book = Atlas.unpack(args.archive.read_bytes())
            state = compile_index(book, supplied_only=args.supplied_only, source=args.source_only)
            if args.format == "full":
                raw = pack(state)
            else:
                from .pocket import pack_small

                raw = pack_small(book, state, args.format == "offline")
            Catalog.decode(book, raw)
            args.index.write_bytes(raw)
            output = dict(
                title=book.title,
                bytes=len(raw),
                terms=len(state["words"]),
                chapters=len(book.sections),
            )
        else:
            reader = Catalog.load(args.archive, args.index)
            names = reader.search(args.query, args.stem_all)
            plan = reader.plan(args.query, args.chapter, args.stem_all) if names else None
            output = dict(
                title=reader.book.title,
                edition=reader.book.edition,
                query=args.query,
                candidates=names[:5],
                views=[] if plan is None else [plan.open(b, not args.whole) for b in args.words],
            )
            if not names:
                output["notice"] = "No matching content words in the index."
        print(json.dumps(output, indent=2, ensure_ascii=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
