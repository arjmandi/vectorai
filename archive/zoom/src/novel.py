"""Look up a missing quotation and open more windows without running another model."""

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

from .collection import Collection
from .data import ROOT

BEFORE = "At the tea table the March Hare offers Alice some wine."
AFTER = "The host calls her manners into question, even though no wine was on the table."


def editions():
    """A demo using the public-domain books kept with the earlier study."""
    source = {}
    for title, key in [
        ("Alice's Adventures in Wonderland", "alice"),
        ("The Wonderful Wizard of Oz", "oz"),
    ]:
        book = json.loads((ROOT.parent / f"bookfield/data/{key}.json").read_bytes())
        items = []
        for section in book:
            for para in section["paragraphs"]:
                items.extend(
                    [
                        s.strip()
                        for s in re.split(
                            r"(?<=[.!?…])\s+(?=[“‘A-Z])|(?<=[.!?]”)\s+(?=[“‘A-Z])", para
                        )
                        if s.strip()
                    ]
                )
        source[title] = items
    return source


def lookup(collection, before, after, depth):
    result = collection.zoom(before, after)
    hashes = {
        name: hashlib.sha256(
            json.dumps(units, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()
        for name, units in collection.lib.texts.items()
    }
    return dict(
        before=before,
        after=after,
        editions=hashes,
        coordinates="zero-based sentence numbers, stop excluded",
        windows=[asdict(v) for v in result.level(depth)],
        predicted_mass=result.expected[:depth].tolist(),
        price_depth={k: len(result.at_price(t)) for k, t in collection.reader.prices.items()},
        maximum_available=len(result.windows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--books", type=Path, help="JSON object mapping titles to ordered lists of sentences"
    )
    parser.add_argument("--before")
    parser.add_argument("--after")
    parser.add_argument("--depth", type=int, default=5, choices=range(1, 17))
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Read JSON lines with before and after fields from stdin",
    )
    args = parser.parse_args()
    books = json.loads(args.books.read_bytes()) if args.books else editions()
    if not isinstance(books, dict) or not all(
        isinstance(s, list) and all(isinstance(t, str) and t.strip() for t in s)
        for s in books.values()
    ):
        parser.error("Provide lists of nonempty sentence strings")
    lib = Collection(books)
    if args.stream:
        for line in sys.stdin:
            if line.strip():
                d = json.loads(line)
                print(
                    json.dumps(
                        lookup(lib, d.get("before", ""), d.get("after", ""), args.depth),
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    else:
        if args.before is None and args.after is None:
            if args.books:
                parser.error("Provide context with --before or --after")
            args.before, args.after = BEFORE, AFTER
        print(
            json.dumps(
                lookup(lib, args.before or "", args.after or "", args.depth),
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
