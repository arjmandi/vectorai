"""Independent whole-view calibration samples. Never open the held labels here."""

import sys
import time
from collections import Counter

import orjson

from src.data import CACHE, key
from src.paragraphs import blocks

from .common import write
from .ladder_data import NEW, ROOT, options, prior
from .reading_data import stamp
from .scidata import contains, load, norm, sentences, source

SAMPLE = [
    ("ladder_edit1", 3, "NeurIPS", 576),
    ("ladder_edit2", 4, "ICLR", 576),
    ("ladder_edit3", 7, "ICLR", 384),
]
FIT = [p for p, _, _, _ in SAMPLE]


def data():
    seen = prior()
    for part in NEW:
        for record in load(part):
            seen.update(stamp(record))
    inventory = []
    tally = []
    for part, shard, venue, cap in SAMPLE:
        why = Counter()
        rows = []
        truth = []
        year = 2023 if part == "ladder_edit3" else 2024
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
            truth.append(
                dict(
                    id=r["id"],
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
        (ROOT / f"train-{part}.json").write_bytes(orjson.dumps(truth))
        info = dict(
            part=part,
            requested=cap,
            selected=len(rows),
            **{k: why[k] for k in ("venue", "absent", "identity", "duplicate", "copy", "short")},
        )
        print(info, flush=True)
        tally.append(info)
    write("edit_inventory", inventory)
    write("edit_sources", tally)


def prepare():
    from .article_fit import chunks
    from .ladder_inputs import Shortlist, block

    engine = Shortlist()
    log = []
    start = time.perf_counter()
    for part, lo, rows, path in chunks(FIT):
        row = block(engine, part, lo, rows, path)
        assert not row["labels"]
        log.append(row)
        if lo % 96 == 0 or len(rows) < 12:
            print(part, lo, len(rows), round(time.perf_counter() - start, 1), flush=True)
            write("edit_inputs", log)
    write("edit_inputs", log)


def predict(arms):
    import torch

    from .ladder_learn import predict as score

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for name in arms:
        for part in FIT:
            score(part, name)


if __name__ == "__main__":
    if sys.argv[1] == "data":
        data()
    elif sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "predict":
        predict(sys.argv[2:])
    else:
        raise ValueError(sys.argv[1])
