"""Extra training-only documents. Keep identifiers for auditing the chronological split."""

import collections
import re

import orjson
import pyarrow.parquet as pq

from src.data import CACHE, key

from .common import write
from .scidata import contains, load, norm, sentences, source


def titlekey(t):
    return re.sub(r"[^a-z0-9]", "", t.casefold())


def main():
    ids = set()
    names = set()
    bodies = set()
    for split in ["learn", "tune", "audit", "reserve", "test"]:
        for r in load(split):
            names.add(titlekey(r["title"]))
            bodies.add(r["bodyhash"])
            ids.add(r["id"])
    ds = pq.ParquetFile(CACHE / "sci7.parquet")
    rows = []
    for b in ds.iter_batches(
        columns=[
            "id",
            "year",
            "title",
            "full_text",
            "abstract",
            "tldr",
            "contributions",
            "contrib_source",
        ],
        batch_size=64,
    ):
        rows.extend(
            r
            for r in b.to_pylist()
            if r["year"] == 2023
            and all(r[k] for k in ["abstract", "contributions", "tldr", "full_text"])
        )
    docs = []
    cnt = collections.Counter()
    for r in sorted(rows, key=lambda a: key(a["id"])):
        if len(docs) >= 1536:
            break
        body = source(r["full_text"])
        name = titlekey(r["title"])
        h = key(body)
        if name in names or h in bodies or r["id"] in ids:
            cnt["duplicate"] += 1
            continue
        if contains(body, norm(r["abstract"])):
            cnt["copy"] += 1
            continue
        s = sentences(body)
        if len(s) < 12:
            cnt["short"] += 1
            continue
        ids.add(r["id"])
        names.add(name)
        bodies.add(h)
        docs.append(
            dict(
                id=r["id"],
                title=r["title"],
                source=r["contrib_source"] or "unspecified",
                sentences=[v[0] for v in s],
                offsets=[v[1] for v in s],
                targets=[norm(r["tldr"]), norm(" ".join(r["contributions"])), norm(r["abstract"])],
                bodyhash=h,
                words=len(body.split()),
            )
        )
        if len(docs) % 256 == 0:
            print(len(docs), cnt, flush=True)
    (CACHE / "sci-augment.json").write_bytes(orjson.dumps(docs))
    write(
        "joint_extra",
        [
            dict(
                year=2023,
                id=r["id"],
                source=r["source"],
                bodyhash=r["bodyhash"],
                words=r["words"],
                sentences=len(r["sentences"]),
            )
            for r in docs
        ],
    )
    write(
        "joint_extra_inventory",
        [
            dict(
                available=len(rows),
                selected=len(docs),
                duplicate=cnt["duplicate"],
                copy32=cnt["copy"],
                short=cnt["short"],
            )
        ],
    )


if __name__ == "__main__":
    main()
