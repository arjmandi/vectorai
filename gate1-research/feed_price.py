"""Write the shortest byte-aligned complete packet for each method and version."""

import argparse
import hashlib
import json
import resource
from time import perf_counter as clock

import torch
from feed_wire import PROGRAMS, SIZE, header, write
from front_read import SHEET
from sign_price import strip
from string_screen import small, source
from surface_fit import CACHE, ROOT

from common import digest, save_json, verify

PATH = CACHE / "feed-prices"
SPEC = ROOT / "feed-writes.json"


def folder(x):
    return PATH / (str(x["i"]) + "-" + x["version"])


def check(row, expected, *, archived=False):
    if (row["i"], row["version"], row["target"], row["uid"]) != (
        expected["i"],
        expected["version"],
        expected["target"],
        expected["uid"],
    ):
        raise ValueError("Wrong target")
    records = row["records"]
    if set(records) != set(PROGRAMS):
        raise ValueError("Missing or repeated program")
    for name, r in records.items():
        rate = r["rate"]
        if (
            rate["header"] != SIZE
            or rate["signs"] + 8 * rate["regions"] != 8 * 480
            or rate["extra"] != rate["signs"]
            or rate["prefix"]
            or rate["padding"]
            or (rate["exact_bits"] + 7) // 8 != r["bytes"] - SIZE - rate["regions"]
            or rate["interval"] != 8 * (r["bytes"] - SIZE - rate["regions"])
        ):
            raise ValueError("Charge mismatch")
        if not archived:
            w = verify(folder(row) / name, r["sha256"]).read_bytes()
            f, g = header(w)
            if (
                g != name
                or len(w) != r["bytes"]
                or f[9] != rate["regions"]
                or f[10] != rate["signs"]
            ):
                raise ValueError("Wrong record")


def items():
    docs = [r for r in json.loads(SHEET.read_text())["rows"] if r["cap"] == 512]
    assert len(docs) == 20 and len(set((x["i"], x["version"]) for x in docs)) == len(docs)
    return docs


def read_spec(archived=False):
    spec = json.loads(SPEC.read_text())
    if spec["source"] != digest(SHEET):
        raise ValueError("Changed source")
    for row, expected in zip(spec["rows"], items(), strict=True):
        check(row, expected, archived=archived)
    return spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    start = clock()
    torch.set_num_threads(1)
    _, p, public, *_ = small()
    docs = items()
    if args.pilot:
        docs = docs[:1]
    old = {
        (r["i"], r["version"], r["method"]): r
        for r in json.loads((ROOT / "compact-price.json").read_text())["rows"]
    }
    rows = []
    for j, item in enumerate(docs, 1):
        high = strip(source(item), 0)
        sha = hashlib.sha256(high).hexdigest()
        dest = folder(item)
        dest.mkdir(exist_ok=True, parents=True)
        path = dest / "written.json"
        if path.exists():
            row = json.loads(path.read_text())
            check(row, item)
            if row["expanded"] != sha:
                raise ValueError("Source changed")
        else:
            row = {k: item[k] for k in ("i", "version", "uid", "target")}
            row.update(expanded=sha, records={})
            for name in PROGRAMS:
                t = clock()
                data, rate = write(high, p, public, name)
                dt = clock() - t
                prev = old.get((item["i"], item["version"], name))
                if prev is not None:
                    assert prev["cap"] == len(data) and prev["exact_bits"] == rate["exact_bits"]
                (dest / name).write_bytes(data)
                row["records"][name] = dict(
                    rate=rate, bytes=len(data), seconds=dt, sha256=hashlib.sha256(data).hexdigest()
                )
            check(row, item)
            save_json(path, row)
        rows.append(row)
        print(j, len(docs), len(PROGRAMS), round(clock() - start, 1), flush=True)
    spec = dict(
        source=digest(SHEET),
        rows=rows,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        elapsed=clock() - start,
    )
    save_json(ROOT / "feed-price-pilot.json" if args.pilot else SPEC, spec)


if __name__ == "__main__":
    main()
