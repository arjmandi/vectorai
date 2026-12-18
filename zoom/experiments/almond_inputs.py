"""Training only. Stage at most one released parquet at a time."""

import csv
import sys
import tempfile
from pathlib import Path
from time import perf_counter as clock

import orjson

from src.almond import HOME, LINK, key, sources
from src.almond_inputs import capture, environment, paths, reopen
from src.almond_labels import count, emit
from src.caraway import PREFIX
from src.data import RESULTS
from src.guten import check
from src.tulip import digest
from src.velocity_store import check_seals

from .caraway_inputs import COLUMNS
from .common import write
from .fetch import download


def signature(seen, sha):
    return key(orjson.dumps([digest(LINK), sha, sorted(seen)]))


def download_one(src, spec, folder, shard, env, seen, proof):
    import pyarrow.parquet as pq

    f = download(PREFIX + src, folder / Path(src).name)
    check(f.stat().st_size == spec[0] and digest(f) == spec[1])
    p = pq.ParquetFile(f)
    meta = orjson.loads(p.schema_arrow.metadata[b"huggingface"])
    check(
        meta["info"]["features"]["annotations"]["feature"]["yes_no_answer"]["names"]
        == ["NO", "YES"]
    )
    deferred = folder / "deferred.bin"
    x, d = capture(
        p.iter_batches(batch_size=8, columns=COLUMNS, use_threads=False), env, seen, deferred, shard
    )
    check(d["raw"] == p.metadata.num_rows)
    y, h = emit(x, d, deferred)
    body = orjson.dumps(dict(panel=dict(**d, targets=h, prefix_hash=proof), groups=count(x, y)))
    r = paths(shard)[2]
    if not r.exists():
        pending = r.with_suffix(".stage")
        pending.write_bytes(body)
        pending.replace(r)
    check(r.read_bytes() == body)


def scan(action):
    check(action in ("pilot", "export", "verify", "rebuild"))
    check_seals(
        "ALMOND-PLAN",
        "ALMOND-PANEL",
        "ALMOND-EXCLUDED",
        "ALMOND-INPUT-CODE",
        "CARAWAY-READ-CODE",
        "CARAWAY-RANK-CODE",
        "CARAWAY-OBSERVATION-CODE",
        "CARAWAY-FITTED",
    )
    if action in ("verify", "rebuild"):
        check_seals("ALMOND-INPUTS")
    env = environment() if action != "verify" else None
    seen = set()
    fresh = False
    panels, groups = [], []
    title = [set(), set()]
    tick = clock()
    for src, spec in sources().items():
        shard = Path(src).name.split("-of-")[0]
        proof = signature(seen, spec[1])
        if action == "rebuild" or not paths(shard)[2].exists():
            check(action != "verify")
            fresh = True
            with tempfile.TemporaryDirectory(dir=HOME) as where:
                print("fetch", shard, flush=True)
                download_one(src, spec, Path(where), shard, env, seen.copy(), proof)
        else:
            check(not fresh)
        x, y, d = reopen(shard)
        row = d["panel"]
        q = {v.decode() for v in x["id"]}
        check(len(q) == row["admitted"] and seen.isdisjoint(q) and row["prefix_hash"] == proof)
        check(d["groups"] == count(x, y))
        for k, b in enumerate(title):
            b.update(x["title"][x["hold"] == k])
        check(title[0].isdisjoint(title[1]))
        panels.append(dict(**row, receipt=digest(paths(shard)[2])))
        groups.extend(dict(shard=shard, **v) for v in d["groups"])
        seen.update(q)
        print(shard, len(q), len(x["crop"]), len(seen), round(clock() - tick, 2), flush=True)
        if action == "pilot":
            break
    if action == "pilot":
        print("checked pilot", flush=True)
        return
    for name, rows in [("almond_panel", panels), ("almond_groups", groups)]:
        if action == "export":
            write(name, rows)
        with (RESULTS / (name + ".csv")).open() as f:
            for a, b in zip(rows, csv.DictReader(f), strict=True):
                check({k: str(v) for k, v in a.items()} == b)
    print("verified", action, len(seen), list(map(len, title)), flush=True)


if __name__ == "__main__":
    scan(sys.argv[1])
