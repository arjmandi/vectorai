"""Verify every distinct visible set, then replay interactive requests. No text is published."""

import argparse
import json
import time
import zlib

import numpy as np

from src.record import NAMES, Record
from src.writer import Writer, assemble

from .accounts_data import HOME, books
from .common import write
from .phrase_policy import estimates

clock = time.perf_counter


def validate(record):
    previous = set()
    for b in record.cumulative:
        view = record.open(words=b)
        if b:
            prior = record.open(words=b - 1)
            assert prior["shown"] < b and prior["next"] == b
        assert view["shown"] == b
        positions = sorted(record.order[:b])
        check = set(positions)
        assert previous <= check and len(check) == b
        groups = [p for p in view["parts"]]
        rebuilt = []
        last = -1
        for part in groups:
            assert part["start"] > last
            last = part["end"]
            assert part["text"] == record.source[part["start"] : last]
            rebuilt.extend(part["text"].split())
        wanted = [record.source[slice(*record.spans[i])] for i in positions]
        assert wanted == rebuilt
        previous = check
    return len(record.cumulative)


def compare_addresses(record, gold):
    same = []
    for j in range(2):
        same.append(sorted(record.order[: record.counts[j]]) == gold[j])
    return same


def audit(split):
    docs = books(split)
    y = estimates(split, "graph")
    expected = json.loads((HOME / f"cores-{split}.json").read_bytes())
    blobs = []
    hold = []
    start = clock()
    for i, doc in enumerate(docs):
        s = doc.body.encode()
        t = clock()
        f = assemble(doc, y[i], "")
        t1 = clock()
        blob = f.pack()
        t2 = clock()
        x = Record.unpack(blob)
        t3 = clock()
        x.verify(doc.body)
        assert all(compare_addresses(x, expected[i]["predict3"]))
        checks = validate(x)
        hold.append(
            [
                len(s),
                len(zlib.compress(s, 9)),
                len(blob),
                checks,
                len(x.marked),
                *x.counts,
                t1 - t,
                t2 - t1,
                t3 - t2,
                np.diff(x.cumulative).max(),
            ]
        )
        blobs.append(blob)
        if i % 100 == 0:
            print("audit", split, i, round(clock() - start, 1), flush=True)
    names = [
        "utf8",
        "zlib",
        "archive",
        "checks",
        "qualifiers",
        *NAMES,
        "prepare_s",
        "pack_s",
        "load_s",
        "longest_step",
    ]
    a = np.array(hold)
    write(
        f"record_{split}",
        [
            dict(
                metric=m,
                n=len(a),
                total=v.sum(),
                av=v.mean(),
                median=np.median(v),
                p95=np.quantile(v, 0.95),
                high=v.max(),
            )
            for m, v in zip(names, a.T, strict=True)
        ],
    )
    return blobs


def render(pairs):
    a = 0
    for doc, amount in pairs:
        x = doc.open(words=amount)
        a += x["shown"] + sum(len(p["text"]) for p in x["parts"])
    return a


def serve(blobs, split):
    t0 = clock()
    pool = [Record.unpack(z) for z in blobs]
    load = clock() - t0
    t0 = clock()
    fixed = [[x.open(level=t) for t in NAMES] for x in pool]
    preload = clock() - t0
    rng = np.random.default_rng(815)
    rows = []
    for mode in ["short", "any", "named"]:
        requests = []
        pairs = []
        for v in rng.integers(len(pool), size=10_000):
            doc = pool[v]
            if mode == "named":
                z = rng.integers(4)
                pairs.append(fixed[v][z])
                n = doc.counts[z]
            else:
                n = int(rng.integers(1, (144 if mode == "short" else len(doc.order)) + 1))
            requests.append((doc, n))

        def lookup(pairs=pairs):
            return sum(x["shown"] + sum(len(p["text"]) for p in x["parts"]) for x in pairs)

        gold = render(requests)
        for label, func in (
            ("ordered", lambda requests=requests: render(requests)),
            ("cached", lookup),
        ):
            if label == "cached" and mode != "named":
                continue
            times = []
            for _ in range(7):
                t0 = clock()
                val = func()
                times.append(clock() - t0)
                assert gold == val
            rows.append(
                dict(
                    mode=mode,
                    implementation=label,
                    requests=len(requests),
                    distinct=len({(x.edition, t) for x, t in requests}),
                    load_s=load,
                    extra_setup_s=preload if label == "cached" else 0,
                    seconds=np.median(times),
                    minimum=min(times),
                    maximum=max(times),
                    average_us=np.median(times) * 1e6 / len(requests),
                )
            )
    write(f"record_{split}_serve", rows)


def end_to_end(split, k, threads, model):
    docs = books(split)
    idx = np.random.default_rng(8493).permutation(len(docs))[:k]
    gold = json.loads((HOME / f"cores-{split}.json").read_bytes())
    y = estimates(split, model)
    t0 = clock()
    compiler = Writer(model, threads)
    load = clock() - t0
    rows = []
    for pos, i in enumerate(idx):
        doc = docs[i]
        t0 = clock()
        raw = compiler.predict(doc)
        t1 = clock()
        rec = assemble(doc, raw, "", arm=model)
        blob = rec.pack()
        t2 = clock()
        loaded = Record.unpack(blob)
        loaded.verify(doc.body)
        t3 = clock()
        error = np.abs(raw - y[i])
        if model == "graph":
            same = compare_addresses(rec, gold[i]["predict3"])
        else:
            c = assemble(doc, y[i], "", arm=model)
            same = compare_addresses(rec, [sorted(c.order[:z]) for z in c.counts[:2]])
        rows.append(
            dict(
                row=i,
                words=sum(doc.words),
                inference_s=t1 - t0,
                compile_s=t2 - t1,
                read_verify_s=t3 - t2,
                bytes=len(blob),
                worst=error.max(),
                mean=error.mean(),
                same_highlights=int(same[0]),
                same_detail=int(same[1]),
                load_s=load,
            )
        )
        if pos % 20 == 0:
            print(pos, rows[-1], flush=True)
    write(f"record_{split}_{model}_{len(rows)}", rows)
    print(
        "seconds",
        sum(r["inference_s"] for r in rows),
        "matches",
        sum(r["same_highlights"] for r in rows),
        sum(r["same_detail"] for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("--online", type=int)
    p.add_argument("--model", default="graph", choices=["graph", "direct"])
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.online:
        end_to_end(a.split, a.online, a.threads, a.model)
    else:
        serve(audit(a.split), a.split)
