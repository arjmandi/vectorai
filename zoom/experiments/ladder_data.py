"""New papers, with exact source locators, isolated references and a duplicate ledger."""

from collections import Counter

import orjson
import pyarrow.parquet as pq

from src.data import CACHE, key
from src.paragraphs import blocks

from .common import write
from .joint_data import titlekey
from .reading_data import stamp
from .scidata import contains, norm, sentences, source

ROOT = CACHE / "ladder"
PANELS = (
    ("ladder_iclr", 5, 2025, "ICLR", 360),
    ("ladder_neurips", 5, 2025, "NeurIPS", 300),
    ("ladder_extra", 4, 2025, "NeurIPS", 240),
    ("ladder_icml", 6, 2025, "ICML", 144),
    ("ladder_emnlp", 3, 2023, "EMNLP", 176),
)
NEW = [a[0] for a in PANELS]
MAIN = NEW[:-1]
TRAIN = ["article_rank1", "article_rank2"]
VALID = ["article_select1", "article_select2"]


def prior():
    files = sorted(p for p in CACHE.glob("sci-*.json") if not p.name.startswith("sci-ladder_"))
    # Future panels must be explicitly classified before a split can be changed.
    if len(files) != 26:
        raise ValueError(f"Expected 26 previous article groups, found {len(files)}")
    seen = set()
    for f in files:
        for record in orjson.loads(f.read_bytes()):
            seen.update(stamp(record))
    return seen


def options(shard, year, venue, seen, why):
    data = pq.ParquetFile(CACHE / f"sci{shard}.parquet")
    fields = [
        "id",
        "year",
        "venue",
        "title",
        "full_text",
        "abstract",
        "contributions",
        "contrib_source",
        "tldr",
    ]
    items = []
    for batch in data.iter_batches(columns=fields, batch_size=16):
        for row in batch.to_pylist():
            if row["year"] != year or row["venue"] != venue:
                continue
            why["venue"] += 1
            if not all(row[k] for k in ("title", "full_text", "abstract", "contributions", "tldr")):
                why["absent"] += 1
                continue
            if ("identity", row["id"]) in seen or ("title", titlekey(row["title"])) in seen:
                why["identity"] += 1
                continue
            items.append(row)
    return sorted(items, key=lambda r: key(r["id"]))


def build():
    ROOT.mkdir(exist_ok=True)
    seen = prior()
    inventory = []
    total = []
    for part, shard, year, venue, cap in PANELS:
        rows, labels = [], []
        why = Counter()
        for r in options(shard, year, venue, seen, why):
            body = source(r["full_text"])
            r["bodyhash"] = key(body)
            fields = stamp(r)
            if fields & seen:
                why["duplicate"] += 1
                continue
            if contains(body, norm(r["abstract"])):
                why["copy"] += 1
                continue
            original = sentences(body)
            if len(original) < 12:
                why["short"] += 1
                continue
            intervals = list(blocks(body))
            if len(intervals) < 12:
                intervals = original
            assert all(body[i : i + len(text)] == text for text, i in intervals)
            assert all(
                i + len(s) <= j
                for (s, i), (_, j) in zip(intervals[:-1], intervals[1:], strict=True)
            )
            seen.update(fields)
            inventory.append(
                dict(
                    split=part,
                    venue=venue,
                    year=year,
                    shard=shard,
                    id=r["id"],
                    bodyhash=r["bodyhash"],
                    source=r["contrib_source"] or "unspecified",
                    sentences=len(intervals),
                    words=len(body.split()),
                )
            )
            rows.append(
                dict(
                    id=r["id"],
                    title=r["title"],
                    bodyhash=r["bodyhash"],
                    sentences=[a for a, _ in intervals],
                    offsets=[i for _, i in intervals],
                    words=len(body.split()),
                )
            )
            labels.append(
                dict(
                    id=r["id"],
                    body=body,
                    source=r["contrib_source"] or "unspecified",
                    targets=[
                        norm(r["tldr"]),
                        norm(" ".join(r["contributions"])),
                        norm(r["abstract"]),
                    ],
                )
            )
            if len(rows) == cap:
                break
        assert rows
        (CACHE / f"sci-{part}.json").write_bytes(orjson.dumps(rows))
        (ROOT / f"held-{part}.json").write_bytes(orjson.dumps(labels))
        info = dict(
            part=part,
            requested=cap,
            selected=len(rows),
            **{k: why[k] for k in ("venue", "absent", "identity", "duplicate", "copy", "short")},
        )
        total.append(info)
        print(info, flush=True)
    write("ladder_inventory", inventory)
    write("ladder_sources", total)


if __name__ == "__main__":
    build()
