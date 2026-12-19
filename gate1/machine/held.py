"""Independent observations after the development policies and test choices are sealed."""

import argparse
import csv
import hashlib
import json
import time

import numpy as np
from common import OUTPUT, digest, save_csv, save_json, verify

from . import assets, criteria, observations, selection, writer
from .data import independent
from .isolate import worker
from .profiles import METRICS, NAMES

HOME = selection.ROOT / "outcomes"
TABLE = OUTPUT / "machine-held.csv"
REFERENCE = OUTPUT / "machine-ceilings.csv"


def original(y, src):
    return dict(z=y, fields=src.fields, early=src.fields, prefix=src.fields, slots=src.slots)


def sealed():
    selection.selected()
    verify(selection.SPECS, checksum("machine-selection.json"))
    verify(selection.PLAN, checksum("machine-choices.csv"))


def checksum(name):
    with open("MACHINE-CHOICES.sha256") as stream:
        hashes = dict(reversed(line.split()) for line in stream if line.strip())
    return hashes[str(OUTPUT / name)]


def collections():
    head = np.load(assets.head())
    with np.load(assets.word_head()) as dat:
        word = dict(dat)
    docs = independent()["test"]
    cases = []
    rows = []
    for doc, (key, y, cap) in zip(docs, selection.cases("test"), strict=True):
        assert key == doc.key
        src = criteria.source(y, head, word)
        truth = observations.prepare(doc, word)
        if len(y) != len(truth.facts) or len(truth.questions) != 100:
            raise ValueError("Invalid collection")
        cases.append((key, doc.group, cap, src, truth))
        rows.append(
            dict(
                input=key,
                group=doc.group,
                cap=cap,
                **observations.evaluate(y, original(y, src), truth),
            )
        )
    if not REFERENCE.exists():
        save_csv(REFERENCE, rows)
    else:
        with REFERENCE.open(newline="") as stream:
            observed = list(csv.DictReader(stream))
        assert observed == [{k: str(v) for k, v in row.items()} for row in rows]
    return cases


def rows_for(code, cases):
    output = HOME / (code + ".csv")
    info = HOME / (code + ".json")
    if info.exists():
        spec = json.loads(info.read_text())
        verify(output, spec["table"])
        verify(selection.SPECS, spec["seal"])
        with output.open(newline="") as f:
            return list(csv.DictReader(f))
    start = time.perf_counter()
    candidates = [c for c in writer.library(code.split("-")[0]) if c.code == code]
    assert len(candidates) == 2
    rows = []
    with worker(code) as client:
        for name, group, cap, src, truth in cases:
            for c in candidates:
                t = time.perf_counter()
                wire = writer.generate(src.state, cap, c, NAMES[0])
                elapsed = time.perf_counter() - t
                if len(wire) > cap:
                    raise ValueError("Over budget")
                r = client.decode(wire)
                loss = criteria.costs(src, r, c, cap, len(wire))
                score = observations.evaluate(src.state, r, truth)
                row = dict(
                    input=name,
                    group=group,
                    candidate=c.key,
                    cap=cap,
                    bytes=len(wire),
                    prefix_bytes=r["prefix_bytes"],
                    sha256=hashlib.sha256(wire).hexdigest(),
                    encode_s=elapsed,
                    **{k: float(r[k]) for k in ("solve_s", "read_s", "prefix_s")},
                    **{"loss_" + k: v for k, v in zip(METRICS, loss, strict=True)},
                    **score,
                )
                rows.append(row)
    if len(rows) != 270:
        raise ArithmeticError("Missing candidate results")
    save_csv(output, rows)
    save_json(info, dict(table=digest(output), seal=digest(selection.SPECS)))
    print("evaluated", code, round(time.perf_counter() - start, 2), flush=True)
    return rows


def main(codes):
    sealed()
    cases = collections()
    rows = []
    for code in codes:
        rows.extend(rows_for(code, cases))
    if tuple(codes) == tuple(selection.codes()):
        assert len(rows) == 135 * sum(len(writer.library(f)) for f in writer.FAMILIES)
        save_csv(TABLE, rows)
        print("verified", len(rows), digest(TABLE), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--codes", nargs="+", choices=selection.codes(), default=selection.codes())
    main(q.parse_args().codes)
