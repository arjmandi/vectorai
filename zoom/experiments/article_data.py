"""Non-overlapping article splits for semantic contextualization."""

from collections import Counter

import orjson

from src.data import CACHE, key
from src.paragraphs import blocks

from .common import write
from .reading_data import rows_from, stamp
from .scidata import contains, load, norm, sentences, source


def make():
    previous = set()
    for name in (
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
        "reading_fit1",
        "reading_fit2",
        "reading_fit3",
        "reading_tune",
        "reading_check",
        "reading_future",
        "reading_transfer",
    ):
        for record in load(name):
            previous.update(stamp(record))
    inventory = []
    for shard, year, venue, groups in [
        (4, 2024, "ICLR", [("rank1", 768), ("select1", 192)]),
        (3, 2024, "NeurIPS", [("rank2", 1024), ("select2", 192)]),
        (4, 2025, "NeurIPS", [("unseen", 768)]),
        (2, 2023, "EMNLP", [("outside", 300)]),
        (7, 2025, "ICML", [("transfer", 256)]),
    ]:
        pool = iter(rows_from(shard, year, venue))
        for tag, count in groups:
            reasons = Counter()
            docs = []
            for row in pool:
                body = source(row["full_text"])
                row["bodyhash"] = key(body)
                fp = stamp(row)
                if previous.intersection(fp):
                    reasons["duplicate"] += 1
                    continue
                if contains(body, norm(row["abstract"])):
                    reasons["copy"] += 1
                    continue
                baseline = sentences(body)
                if len(baseline) < 12:
                    reasons["short"] += 1
                    continue
                units = list(blocks(body))
                if len(units) < 12:
                    units = baseline
                previous.update(fp)
                entry = dict(
                    id=row["id"],
                    title=row["title"],
                    bodyhash=row["bodyhash"],
                    source=row["contrib_source"] or "unspecified",
                    sentences=[t for t, _ in units],
                    offsets=[i for _, i in units],
                    words=len(body.split()),
                    targets=[
                        norm(row["tldr"]),
                        norm(" ".join(row["contributions"])),
                        norm(row["abstract"]),
                    ],
                )
                docs.append(entry)
                inventory.append(
                    dict(
                        split=tag,
                        venue=venue,
                        shard=shard,
                        year=year,
                        id=entry["id"],
                        bodyhash=entry["bodyhash"],
                        source=entry["source"],
                        words=entry["words"],
                        sentences=len(units),
                    )
                )
                if len(docs) == count:
                    break
            print(tag, len(docs), count, dict(reasons), flush=True)
            (CACHE / f"sci-article_{tag}.json").write_bytes(orjson.dumps(docs))
    write("article_inventory", inventory)


if __name__ == "__main__":
    make()
