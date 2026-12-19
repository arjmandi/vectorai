"""Deduplicate the additional SciZoom corpus and record both sets of literal boundaries."""

from collections import Counter

import orjson
import pyarrow.parquet as pq

from src.data import CACHE, key
from src.paragraphs import blocks

from .common import write
from .joint_data import titlekey
from .scidata import contains, load, norm, sentences, source


def stamp(r):
    return {("identity", r["id"]), ("title", titlekey(r["title"])), ("body", r["bodyhash"])}


def rows_from(shard, year, venue):
    ds = pq.ParquetFile(CACHE / f"sci{shard}.parquet")
    keep = []
    for b in ds.iter_batches(
        columns=[
            "id",
            "year",
            "venue",
            "title",
            "full_text",
            "abstract",
            "contributions",
            "contrib_source",
            "tldr",
        ],
        batch_size=32,
    ):
        keep.extend(
            x
            for x in b.to_pylist()
            if x["venue"] == venue
            and x["year"] == year
            and all(x[t] for t in ("title", "full_text", "abstract", "contributions", "tldr"))
        )
    return sorted(keep, key=lambda x: key(x["id"]))


def build():
    prior = set()
    for tag in [
        "learn",
        "augment",
        "tune",
        "audit",
        "reserve",
        "test",
        "path",
        "views_fit",
        "views_tune",
        "views_check",
        "views_icml",
        "views_neurips",
    ]:
        for r in load(tag):
            prior.update(stamp(r))
    inventory = []
    for shard, year, venue, sets in [
        (1, 2021, "ICLR", [("fit1", 1024)]),
        (2, 2022, "ICLR", [("fit2", 1024)]),
        (2, 2023, "NeurIPS", [("fit3", 1536)]),
        (3, 2024, "NeurIPS", [("tune", 256), ("check", 128)]),
        (4, 2025, "NeurIPS", [("future", 1024)]),
        (3, 2023, "EMNLP", [("transfer", 512)]),
    ]:
        available = iter(rows_from(shard, year, venue))
        for split, n in sets:
            counts = Counter()
            docs = []
            for row in available:
                body = source(row["full_text"])
                row["bodyhash"] = key(body)
                fp = stamp(row)
                if prior.intersection(fp):
                    counts["duplicate"] += 1
                    continue
                if contains(body, norm(row["abstract"])):
                    counts["overlap"] += 1
                    continue
                old = sentences(body)
                if len(old) < 12:
                    counts["short"] += 1
                    continue
                updated = list(blocks(body))
                if len(updated) < 12:
                    counts["recovered_old"] += 1
                    updated = old
                prior.update(fp)
                args = dict(
                    id=row["id"],
                    title=row["title"],
                    bodyhash=row["bodyhash"],
                    source=row["contrib_source"] or "unspecified",
                    sentences=[s for s, _ in updated],
                    offsets=[i for _, i in updated],
                    words=len(body.split()),
                    targets=[
                        norm(row["tldr"]),
                        norm(" ".join(row["contributions"])),
                        norm(row["abstract"]),
                    ],
                )
                if not split.startswith("fit"):
                    args["baseline"] = [s for s, _ in old]
                docs.append(args)
                inventory.append(
                    dict(
                        split=split,
                        venue=venue,
                        shard=shard,
                        year=year,
                        id=args["id"],
                        bodyhash=args["bodyhash"],
                        source=args["source"],
                        words=args["words"],
                        before=len(old),
                        after=len(updated),
                        changed=int(old != updated),
                    )
                )
                if len(docs) == n:
                    break
            print(split, len(docs), n, dict(counts), flush=True)
            assert len(docs) > 0
            (CACHE / f"sci-reading_{split}.json").write_bytes(orjson.dumps(docs))
    write("reading_inventory", inventory)


if __name__ == "__main__":
    build()
