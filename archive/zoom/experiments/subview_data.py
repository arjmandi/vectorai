"""The remainder of the public three-level paper corpus after all earlier panels."""

import sys
import time
from collections import Counter

import orjson
import pyarrow.parquet as pq

from src.data import CACHE, key
from src.paragraphs import blocks

from .common import write
from .joint_data import titlekey
from .ladder_data import ROOT
from .reading_data import stamp
from .scidata import contains, load, norm, sentences, source

NAMES = tuple(f"ladder_rest{i}" for i in range(8))


def existing():
    paths = sorted(x for x in CACHE.glob("sci-*.json") if not x.name.startswith("sci-ladder_rest"))
    if len(paths) != 48:
        raise ValueError(f"Expected all 48 prior paper groups, received {len(paths)}")
    seen = set()
    for path in paths:
        for record in orjson.loads(path.read_bytes()):
            seen.update(stamp(record))
    if sum(k == "identity" for k, v in seen) != 19935:
        raise ValueError("Check prior identifiers")
    return seen


def trim(r):
    body = source(r["full_text"])
    if contains(body, norm(r["abstract"])):
        return "copy", None, None
    original = sentences(body)
    if len(original) < 12:
        return "short", None, None
    intervals = list(blocks(body))
    if len(intervals) < 12:
        intervals = original
    assert all(body[i : i + len(s)] == s for s, i in intervals)
    assert all(
        i + len(s) <= j for (s, i), (_, j) in zip(intervals[:-1], intervals[1:], strict=True)
    )
    x = dict(
        id=r["id"],
        title=r["title"],
        bodyhash=key(body),
        sentences=[s for s, _ in intervals],
        offsets=[i for _, i in intervals],
        words=len(body.split()),
    )
    z = dict(
        id=r["id"],
        body=body,
        source=r["contrib_source"] or "unspecified",
        targets=[norm(r["tldr"]), norm(" ".join(r["contributions"])), norm(r["abstract"])],
    )
    return "retained", x, z


def build():
    ROOT.mkdir(exist_ok=True, parents=True)
    seen = existing()
    inventory = []
    reports = []
    fields = "id year venue title full_text abstract contributions contrib_source tldr".split()
    for shard, part in enumerate(NAMES):
        source_file = pq.ParquetFile(CACHE / f"sci{shard}.parquet")
        cand = []
        why = Counter()
        for batch in source_file.iter_batches(columns=fields, batch_size=24, use_threads=False):
            for r in batch.to_pylist():
                if not all(
                    r[k] for k in ("title", "full_text", "abstract", "contributions", "tldr")
                ):
                    why["absent"] += 1
                elif ("identity", r["id"]) in seen or ("title", titlekey(r["title"])) in seen:
                    why["earlier"] += 1
                else:
                    cand.append(r)
        records, answers = [], []
        for r in sorted(cand, key=lambda q: key(q["id"])):
            status, x, z = trim(r)
            if x is None:
                why[status] += 1
                continue
            fields_used = stamp(x)
            if fields_used & seen:
                why["duplicate"] += 1
                continue
            seen.update(fields_used)
            inventory.append(
                dict(
                    split=part,
                    shard=shard,
                    venue=r["venue"],
                    year=r["year"],
                    id=x["id"],
                    bodyhash=x["bodyhash"],
                    sentences=len(x["sentences"]),
                    words=x["words"],
                )
            )
            records.append(x)
            answers.append(z)
        report = dict(
            split=part,
            rows=source_file.metadata.num_rows,
            eligible=len(cand),
            selected=len(records),
            **{k: why[k] for k in ("absent", "earlier", "duplicate", "copy", "short")},
        )
        assert report["rows"] == len(records) + sum(why.values())
        reports.append(report)
        (CACHE / f"sci-{part}.json").write_bytes(orjson.dumps(records))
        (ROOT / f"held-{part}.json").write_bytes(orjson.dumps(answers))
        print(report, flush=True)
    write("subview_inventory", inventory)
    write("subview_sources", reports)
    print("new papers", len(inventory), flush=True)


def parts():
    return [p for p in NAMES if len(load(p))]


def prepare(mode):
    rows = []
    start = time.perf_counter()
    if mode == "input":
        from .article_fit import chunks
        from .ladder_inputs import Shortlist, block

        engine = Shortlist()
        for part, lo, docs, path in chunks(parts()):
            row = block(engine, part, lo, docs, path)
            assert not row["labels"]
            rows.append(row)
            if lo % 120 == 0 or len(docs) < 12:
                print(part, lo, len(docs), round(time.perf_counter() - start, 1), flush=True)
        write("subview_input", rows)
    elif mode == "graph":
        from . import edit_build, edit_scores

        edit_build.SPLITS["subview"] = parts()
        edit_build.run("subview")
        edit_scores.run("subview")
    elif mode in ("encode", "field", "predict"):
        import torch

        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        if mode == "encode":
            from .article_encode import Encoder, run

            model = Encoder()
            for p in parts():
                run(model, p)
        elif mode == "field":
            from .ladder_field import Reads, process

            model = Reads()
            for p in parts():
                records = load(p)
                for k in range(0, len(records), 12):
                    rows.append(process(model, p, k, records[k : k + 12]))
                    if k % 60 == 0 or k + 12 >= len(records):
                        print(p, k, len(rows), round(time.perf_counter() - start, 1), flush=True)
                write("subview_field", rows)
        else:
            from src.edit_features import OBSERVED

            from .ladder_learn import predict

            for p in parts():
                for m in OBSERVED:
                    predict(p, m)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    if sys.argv[1] == "data":
        build()
    else:
        prepare(sys.argv[1])
