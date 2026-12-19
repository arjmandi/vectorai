"""Fresh cross-venue comparison. No source or abstract text is distributed."""

from collections import Counter

import orjson
import pyarrow.parquet as pq

from src.data import CACHE, key

from .common import write
from .joint_data import titlekey
from .scidata import contains, load, norm, sentences, source


def make():
    old = set()

    def fingerprints(r):
        return {("id", r["id"]), ("title", titlekey(r["title"])), ("body", r["bodyhash"])}

    for split in ["learn", "augment", "tune", "audit", "reserve", "test", "path"]:
        for r in load(split):
            old.update(fingerprints(r))
    inventory = []
    for venue, shard, sets in [
        ("ICLR", 5, [("views_fit", 1536), ("views_tune", 192), ("views_check", 128)]),
        ("ICML", 6, [("views_icml", 768)]),
        ("NeurIPS", 5, [("views_neurips", 512)]),
    ]:
        data = pq.ParquetFile(CACHE / f"sci{shard}.parquet")
        rows = []
        for batch in data.iter_batches(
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
            batch_size=64,
        ):
            rows.extend(
                r
                for r in batch.to_pylist()
                if r["year"] == 2025
                and r["venue"] == venue
                and all(r[k] for k in ["title", "full_text", "abstract", "contributions", "tldr"])
            )
        heap = sorted(rows, key=lambda x: key(x["id"]))
        source_rows = iter(heap)
        for tag, n in sets:
            cnt = Counter()
            docs = []
            for row in source_rows:
                text = source(row["full_text"])
                row["bodyhash"] = key(text)
                stamp = fingerprints(row)
                if old.intersection(stamp):
                    cnt["duplicate"] += 1
                    continue
                if contains(text, norm(row["abstract"])):
                    cnt["overlap"] += 1
                    continue
                s = sentences(text)
                if len(s) < 12:
                    cnt["short"] += 1
                    continue
                old.update(stamp)
                r = dict(
                    id=row["id"],
                    title=row["title"],
                    bodyhash=row["bodyhash"],
                    source=row["contrib_source"] or "unspecified",
                    sentences=[x for x, _ in s],
                    offsets=[i for _, i in s],
                    words=len(text.split()),
                    targets=[
                        norm(row["tldr"]),
                        norm(" ".join(row["contributions"])),
                        norm(row["abstract"]),
                    ],
                )
                docs.append(r)
                inventory.append(
                    dict(
                        split=tag,
                        venue=venue,
                        shard=shard,
                        year=2025,
                        id=r["id"],
                        bodyhash=r["bodyhash"],
                        source=r["source"],
                        words=r["words"],
                        sentences=len(s),
                    )
                )
                if len(docs) == n:
                    break
            print(tag, len(docs), dict(cnt), flush=True)
            assert len(docs) == n
            (CACHE / ("sci-" + tag + ".json")).write_bytes(orjson.dumps(docs))
    write("views_inventory", inventory)


if __name__ == "__main__":
    make()
