"""Direct lossless entropy controls, applied only to the same charged observations."""

import csv
import hashlib
import json
import resource
import sys
import zlib
from pathlib import Path
from time import perf_counter as clock

from generic_wire import HEADER, OPTIONS, decode, encode

ROOT = Path(__file__).resolve().parent


def save(name, rows):
    tmp = ROOT / (name + ".part")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(ROOT / name)


def main():
    start = clock()
    cases = [
        x for x in json.loads((ROOT / "front-records.json").read_text())["rows"] if x["cap"] == 512
    ]
    reference = {
        (r["i"], r["version"]): r["input"]
        for r in json.loads((ROOT / "refresh-writes.json").read_text())["rows"]
    }
    if len(cases) != 20 or len(reference) != 20:
        raise ValueError("Unexpected cohort")
    ledger = []
    for j, item in enumerate(cases, 1):
        i, v = item["i"], item["version"]
        path = ROOT / "tmp" / "surface" / "front-dev" / f"{i}-{v}-512" / "checked"
        buf = path.read_bytes()
        if hashlib.sha256(buf).hexdigest() != item["arms"]["checked"]["sha256"]:
            raise ValueError("Changed source")
        for region, method in OPTIONS:
            t = clock()
            packet = encode(buf, region, method)
            write = clock()
            result = decode(packet)
            end = clock()
            if hashlib.sha256(result).hexdigest() != reference[i, v]:
                raise ValueError("Different normalized observations")
            k = HEADER.unpack_from(buf)[9]
            ledger.append(
                dict(
                    i=i,
                    version=v,
                    scope=region,
                    method=method,
                    raw_regions=k,
                    raw_signs=480 - k,
                    cap=len(packet),
                    header=12,
                    stored=len(packet) - 12,
                    sha256=hashlib.sha256(packet).hexdigest(),
                    write_s=write - t,
                    read_s=end - write,
                )
            )
        print(j, len(cases), round(clock() - start, 1), flush=True)
    save("generic-raw.csv", ledger)
    summary = []
    for region, method in OPTIONS:
        items = [x for x in ledger if x["scope"] == region and x["method"] == method]
        prices = [x["cap"] for x in items]
        summary.append(
            dict(
                scope=region,
                method=method,
                records=len(prices),
                mean=sum(prices) / len(prices),
                minimum=min(prices),
                maximum=max(prices),
                fits=sum(k <= 448 for k in prices),
                write_s=sum(x["write_s"] for x in items),
                read_s=sum(x["read_s"] for x in items),
            )
        )
    save("generic-summary.csv", summary)
    meta = dict(
        python=sys.version.split()[0],
        zlib=zlib.ZLIB_RUNTIME_VERSION,
        seconds=clock() - start,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        records=len(ledger),
    )
    (ROOT / "generic-audit.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
