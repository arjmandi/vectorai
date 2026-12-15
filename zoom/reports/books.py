"""Compile four normalized public-domain volumes and verify the source-only book files."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
DEMO = ROOT.parent / "bookfield" / "data"
WORKS = {
    "alice": (
        "Alice’s Adventures in Wonderland",
        "Lewis Carroll",
        ["wine tea", "rabbit watch", "Queen croquet", "Hatter witness"],
    ),
    "oz": (
        "The Wonderful Wizard of Oz",
        "L. Frank Baum",
        ["silver shoes", "yellow brick", "winged monkeys", "courage"],
    ),
    "glass": (
        "Through the Looking-Glass",
        "Lewis Carroll",
        ["Humpty Dumpty", "Jabberwocky", "Red Queen", "unicorn cake"],
    ),
    "wild": (
        "The Call of the Wild",
        "Jack London",
        ["Buck snow", "John Thornton", "sled", "forest"],
    ),
}


def source(key):
    parts = json.loads((DEMO / (key + ".json")).read_bytes())
    pieces = []
    chapters = []
    pos = 0
    for ch in parts:
        text = "\n\n".join(ch["paragraphs"])
        end = pos + len(text.split())
        pieces.append(text)
        chapters.append((pos, end, ch["title"]))
        pos = end
    return "\n\n".join(pieces), chapters


def files(key):
    return OUT / (key + "-planned.vza"), OUT / (key + ".vxl")


def compile_shelf():
    from src.catalog import Catalog, compile_index
    from src.pocket import pack_small
    from src.story_compile import Compiler

    model = Compiler(promise=True)
    records = []
    for key, (title, _, queries) in WORKS.items():
        text, chapters = source(key)
        t0 = perf_counter()
        book = model.encode(text, chapters, title)
        a = book.pack()
        t1 = perf_counter()
        state = compile_index(book)
        b = pack_small(book, state, True)
        t2 = perf_counter()
        data, index = files(key)
        if key == "alice":
            assert data.read_bytes() == a and index.read_bytes() == b
        else:
            data.write_bytes(a)
            index.write_bytes(b)
        read = Catalog.load(data, index)
        t3 = perf_counter()
        assert read.book.text == text and len(chapters) == len(book.sections)
        for q in queries:
            result = read.search(q)
            assert result, (q, key)
            plan = read.plan(q)
            assert plan.open(plan.total)["anchor_visible"]
            print(key, q, result[0]["name"], plan.open(21)["text"][:54], flush=True)
        records.append(
            dict(
                book=key,
                words=sum(book.cost),
                sentences=len(book.cost),
                sections=len(chapters),
                terms=len(read.addr),
                uncompressed=len(text.encode()),
                archive=len(a),
                index=len(b),
                write=t1 - t0,
                search_index=t2 - t1,
                load=t3 - t2,
                edition=book.edition,
            )
        )
    with (ROOT / "results" / "offline_books.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def export(key):
    from src.atlas import Atlas
    from src.pocket import unpack_small

    data, index = files(key)
    blob = data.read_bytes()
    book = Atlas.unpack(blob)
    raw = index.read_bytes()
    state = unpack_small(book, raw)
    assert max(map(ord, book.text)) <= 65535
    assert book.text == source(key)[0]
    _, author, examples = WORKS[key]
    return dict(
        key=key,
        title=book.title,
        author=author,
        text=book.text,
        sections=book.sections,
        cost=book.cost,
        ranks=book.ranks,
        rates=book.rates,
        scale=state["scale"],
        step=state["step"],
        aliases=[f for k, _, f, _ in state["words"] if len(f) > 1],
        stop=[k for k, s, _, _ in state["words"] if s],
        edition=book.edition,
        bytes=len(blob),
        index=len(raw),
        examples=examples,
        url=json.loads((DEMO / "sources.json").read_bytes())["books"][key]["repository"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not args.check:
        compile_shelf()
    for k in WORKS:
        print(k, export(k)["edition"])
