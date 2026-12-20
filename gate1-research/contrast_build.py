"""Construct, serialize, price and verify the full development comparison before any reads."""

import hashlib
import json
import resource
from time import perf_counter as clock

from contrast_pilot import GUIDES
from contrast_wire import encode, parse
from front_read import SHEET
from relation_assets import shared
from scope_sources import VERSIONS, prepare
from sketch_wire import prefix
from string_screen import source
from surface_fit import CACHE, ROOT
from surface_public import context, embeddings
from turn_write import sq

from common import digest, save_json, verify

DEPTH = 2
SCHEDULE = (64, 128)
CAP = 448
ARMS = tuple(f"b{width}_{rule}" for width in SCHEDULE for rule in GUIDES)
FOLDER = CACHE / "contrast"
SPEC = ROOT / "contrast-writes.json"


def folder(row):
    return FOLDER / (str(row["i"]) + "-" + row["version"])


def verify_packet(w, receipt, arm):
    base, guide, depth, width, bits = parse(w)
    r = receipt["rate"]
    if (
        depth != DEPTH
        or arm != f"b{width}_{guide}"
        or width not in SCHEDULE
        or len(w) != CAP
        or r["header"] != 32
        or r["padding"]
        or 8 * (CAP - 32 - r["regions"]) != r["angles"] + r["extra"]
        or r["extra"] != width
        or len(base) * 8 != CAP * 8 - width
        or len(bits) != width
    ):
        raise ValueError("Uncharged observation")
    return base


def read_spec():
    raw = json.loads(SPEC.read_text())
    rows = raw["rows"]
    if (
        raw["source"] != digest(SHEET)
        or raw["cap"] != CAP
        or [(x["i"], x["version"]) for x in rows] != [(i, v) for i in range(5) for v in VERSIONS]
    ):
        raise ValueError("Wrong pilot list")
    for row in rows:
        if set(row["records"]) != set(ARMS):
            raise ValueError("Incomplete write")
    return rows


def write_set(h, assets, original, folder, pre):
    records = {}
    for width in SCHEDULE:
        for guide in GUIDES:
            name = f"b{width}_{guide}"
            t = clock()
            base = prefix(original, width)
            b, r = encode(base, assets, guide, DEPTH, width, h)
            dt = clock() - t
            path = folder / name
            if path.exists() and path.read_bytes() != b:
                raise ValueError("Prior write changed")
            path.write_bytes(b)
            item = dict(sha256=digest(path), pre_s=pre, extra_s=dt, write_s=pre + dt, rate=r)
            if verify_packet(verify(path, item["sha256"]).read_bytes(), item, name) != base:
                raise ValueError("Different prefix")
            records[name] = item
    return records


def main():
    start = clock()
    assets = shared()
    m, tok = assets[:2]
    m.requires_grad_(False)
    docs, meta = prepare(tok)
    cases = [x for x in json.loads(SHEET.read_text())["rows"] if x["cap"] == CAP]
    rows = []
    for row in cases:
        i, v = row["i"], row["version"]
        if row["uid"] != meta["dev"][i]["uids"][v]:
            raise ValueError("Unexpected source")
        raw = docs["dev"][i][v]
        h = context(m, embeddings(m)[raw])
        if row["target"] != hashlib.sha256(h.tobytes()).hexdigest():
            raise ValueError("Target changed")
        base = source(row)
        initial = row["arms"]["checked"]
        dest = folder(row)
        dest.mkdir(exist_ok=True, parents=True)
        records = write_set(h, assets, base, dest, initial["pre_s"] + initial["encode_s"])
        out = {k: row[k] for k in ("i", "version", "target", "uid", "center", "encoder_s")}
        rows.append(dict(**out, records=records, group=meta["dev"][i]["group"], energy=sq(h)))
        print(len(rows), len(cases), i, v, len(records), round(clock() - start, 1), flush=True)
    save_json(
        SPEC,
        dict(
            cap=CAP,
            source=digest(SHEET),
            rows=rows,
            elapsed_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    read_spec()


if __name__ == "__main__":
    main()
