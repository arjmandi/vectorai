"""Fetch only raw JSON from the benchmark authors. No unpickling."""

import hashlib
import sys
import time

import orjson

from src.alter import CHANGES, DIR, image

from .common import write


def run(download):
    DIR.mkdir(exist_ok=True, parents=True)
    stats = []
    start = time.monotonic()
    for name in ("adver", *CHANGES):
        data = image(name, download)
        digest = hashlib.sha256(data).hexdigest()
        rows = orjson.loads(data)
        if len(rows) != len({x["_id"] for x in rows}) or len(rows) != 12576:
            raise ValueError("Unknown panel")
        report = dict(panel=name, n=len(rows), size=len(data), sha256=digest)
        stats.append(report)
        print(name, len(rows), digest, round(time.monotonic() - start, 1), flush=True)
        del rows, data
    write("alter_input", stats)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["fetch"]):
        raise ValueError("Use fetch to obtain the authors' data files")
    run(len(sys.argv) == 2)
