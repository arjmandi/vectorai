"""Only passage order, passage text and question strings enter a searchable book."""

import csv
import json
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from src.data import CACHE, RESULTS, key
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .fable_data import RAW, same

PIN = "5f0f6f10d92a819f8efac7c10c0c983033bbe430"
HASHES = {
    "gutenqa_chunks": "ee544a9c7e046464c3ff9329b33e848a9d7a29d7936d4cff92ed1b984549397d",
    "questions": "7d5b9ab95cfd78afa606e77c84d67ff12f0235978d9ab9b03f483af7952ff516",
}
BASE = "https://huggingface.co/datasets/LumberChunker/GutenQA/resolve/" + PIN + "/"
ROOT = CACHE / "guten"
COUNTS = dict(train=24, val=16, test=60)
ORDER = sorted(range(100), key=lambda k: key(f"guten:v1:{k}"))
SPLIT = dict(zip(ORDER, [k for k, n in COUNTS.items() for _ in range(n)], strict=True))


def require(ok, message="Invalid book or query"):
    if not ok:
        raise ValueError(message)


def table(name, columns):
    import pyarrow.parquet as pq

    want = HASHES[name]
    RAW.mkdir(exist_ok=True, parents=True)
    file = RAW / (name + ".parquet")
    if not file.exists():
        part = file.with_suffix(".pending")
        subprocess.run(
            [
                "curl",
                "--max-time",
                "180",
                "--retry",
                "2",
                "-fsSL",
                BASE + file.name,
                "-o",
                str(part),
            ],
            check=True,
        )
        require(digest(part) == want)
        part.rename(file)
    require(digest(file) == want, "Check upstream file")
    return pq.read_table(file, columns=columns, use_threads=False).to_pylist()


def groups(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["Book ID"]].append(r)
    require(sorted(out) == list(range(100)), "Book IDs")
    return out


@dataclass
class Book:
    chunks: list[str]
    questions: list[str]

    def breaks(self):
        return np.cumsum([0, *(len(t.split()) for t in self.chunks)], dtype=np.int64)


def arrange(chunks, requests):
    require([r["Chunk ID"] for r in chunks] == list(range(len(chunks))))
    d = [r["Chunk"] for r in chunks]
    q = sorted((r["Question"] for r in requests), key=key)
    require(d and q and len(q) == len(set(q)))
    require(all(t and t.strip() for t in (*d, *q)))
    return Book(d, q)


def file(idx):
    return ROOT / f"{int(idx)}.json"


def put(book, dest):
    data = json.dumps(vars(book), ensure_ascii=False, separators=(",", ":")).encode()
    if dest.exists():
        require(dest.read_bytes() == data)
    else:
        dest.write_bytes(data)
    return digest(dest)


def inputs(meta):
    src = file(meta["book"])
    require(digest(src) == meta["input"])
    z = Book(**json.loads(src.read_bytes()))
    require(len(z.questions) == int(meta["questions"]) and len(z.chunks) == int(meta["passages"]))
    return z


def catalog(split=None, name="guten_data"):
    require(split is None or split in COUNTS)
    with (RESULTS / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    require([int(r["book"]) for r in rows] == ORDER)
    require(all(r["split"] == SPLIT[int(r["book"])] for r in rows))
    return [r for r in rows if split is None or r["split"] == split]


def run():
    check_seals("GUTEN-PLAN")
    ROOT.mkdir(exist_ok=True, parents=True)
    d = groups(table("gutenqa_chunks", ["Book ID", "Chunk ID", "Chunk"]))
    q = groups(table("questions", ["Book ID", "Question"]))
    books, requests, pieces, entire = {}, {}, {}, {}
    for i in ORDER:
        book = books[i] = arrange(d[i], q[i])
        require(len(book.questions) == 30)
        requests[i] = [key(same(t)) for t in book.questions]
        pieces[i] = [key(same(t)) for t in book.chunks]
        entire[i] = key(same(" ".join(book.chunks)))
    require(len(set(entire.values())) == 100)
    fq = Counter(h for p in requests.values() for h in p)
    fp = Counter(h for p in pieces.values() for h in p)
    rows = []
    for i, b in books.items():
        cuts = b.breaks()
        other_q = set(h for j in ORDER if SPLIT[j] != SPLIT[i] for h in requests[j])
        other_p = set(h for j in ORDER if SPLIT[j] != SPLIT[i] for h in pieces[j])
        sha = put(b, file(i))
        row = dict(
            book=i,
            split=SPLIT[i],
            questions=len(b.questions),
            passages=len(b.chunks),
            words=cuts[-1],
            shortest=np.diff(cuts).min(),
            longest=np.diff(cuts).max(),
            repeated_questions=sum(fq[k] > 1 for k in requests[i]),
            cross_questions=sum(k in other_q for k in requests[i]),
            repeated_passages=sum(fp[k] > 1 for k in pieces[i]),
            cross_passages=sum(k in other_p for k in pieces[i]),
            input=sha,
            size=file(i).stat().st_size,
        )
        require(inputs(row) == b)
        rows.append(row)
    for k, total in (("words", 12083122), ("passages", 36917), ("questions", 3000)):
        require(sum(r[k] for r in rows) == total)
    require(not (RESULTS / "guten_data.csv").exists())
    write("guten_data", rows)
    for k, n in COUNTS.items():
        group = catalog(k)
        require(len(group) == n)
        print(
            k,
            n,
            {
                p: sum(int(r[p]) for r in group)
                for p in ("words", "passages", "cross_questions", "cross_passages")
            },
        )


if __name__ == "__main__":
    run()
