"""A fresh presentation test, separate from all early readings and score calibration."""

import sys
import time
from collections import Counter

import orjson

from src.data import CACHE, key
from src.paragraphs import blocks

from .common import write
from .edit_data import FIT
from .ladder_data import NEW, ROOT, options, prior
from .reading_data import stamp
from .scidata import contains, load, norm, sentences, source

PANELS = (
    ("ladder_align1", 5, 2025, "ICLR", 360),
    ("ladder_align2", 4, 2025, "NeurIPS", 360),
    ("ladder_align3", 5, 2025, "NeurIPS", 360),
    ("ladder_align4", 7, 2025, "ICML", 360),
    ("ladder_align5", 3, 2023, "EMNLP", 168),
    ("ladder_align6", 6, 2025, "ICML", 360),
    ("ladder_align7", 3, 2024, "NeurIPS", 360),
    ("ladder_align8", 3, 2024, "ICLR", 360),
    ("ladder_align9", 4, 2024, "ICLR", 360),
    ("ladder_align10", 2, 2023, "NeurIPS", 360),
    ("ladder_align11", 7, 2023, "ICLR", 360),
    ("ladder_align12", 1, 2022, "ICLR", 360),
    ("ladder_align13", 2, 2022, "ICLR", 360),
    ("ladder_align14", 1, 2021, "ICLR", 360),
)
MAIN = [p[0] for p in PANELS[:3]]
TRANSFER = PANELS[4][0]


def parts():
    return [s for s, *_ in PANELS if (CACHE / f"sci-{s}.json").exists() and len(load(s))]


def build():
    ROOT.mkdir(exist_ok=True)
    seen = prior()
    for part in [*NEW, *FIT]:
        for row in load(part):
            seen.update(stamp(row))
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
    write("alignment_inventory", inventory)
    write("alignment_sources", total)


def encode():
    import torch

    from .article_encode import Encoder, run

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    net = Encoder()
    for part in parts():
        run(net, part)


def prepare():
    from .article_fit import chunks
    from .ladder_inputs import Shortlist, block

    engine = Shortlist()
    rows = []
    start = time.perf_counter()
    for part, lo, docs, path in chunks(parts()):
        row = block(engine, part, lo, docs, path)
        assert not row["labels"]
        rows.append(row)
        if lo % 120 == 0 or len(docs) < 12:
            print(part, lo, len(docs), round(time.perf_counter() - start, 1), flush=True)
            write("alignment_inputs", rows)
    write("alignment_inputs", rows)


def field():
    import torch

    from .ladder_field import Reads, process

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    engine = Reads()
    out = []
    start = time.perf_counter()
    for part in parts():
        rows = load(part)
        for k in range(0, len(rows), 12):
            stats = process(engine, part, k, rows[k : k + 12])
            out.append(stats)
            if k % 60 == 0 or k + 12 >= len(rows):
                print(part, k, stats["pairs"], round(time.perf_counter() - start, 1), flush=True)
                write("alignment_field", out)


def predict():
    import torch

    from src.edit_features import OBSERVED

    from .ladder_learn import predict as score

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for part in parts():
        for name in OBSERVED:
            score(part, name)


if __name__ == "__main__":
    {"data": build, "encode": encode, "prepare": prepare, "field": field, "predict": predict}[
        sys.argv[1]
    ]()
