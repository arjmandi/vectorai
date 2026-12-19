"""Portable verification of a coverage optimum using the release's numerical menus.

Run 'python -m src.finish_proof path.jsonl.zst'. No original text or network.
"""

import hashlib
import io
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import zstandard as zstd

from .finish_field import Field, Menu
from .finish_tree import verify

VERSION = 1


def numeric(field, menus, cap):
    return dict(
        cap=cap,
        weight=field.w.tolist(),
        linear=field.linear.tolist(),
        root=field.root.tolist(),
        options=[[v.fee.tolist(), v.cover.tolist()] for v in menus],
    )


def instance(panel):
    f = Field(*[np.array(panel[k], "d") for k in ("weight", "linear", "root")])
    offers = []
    for cost, z in panel["options"]:
        if any(type(n) is not int or n < 0 or n > 4096 for n in cost):
            raise ValueError("Invalid source cost")
        # A certificate need not include the text or its sentence coordinates.
        index = np.zeros(len(cost), "i")
        offers.append(Menu(index, index, np.array(cost, "i"), np.array(z, "d"), 0))
    return f, offers


def record(item, field, menus, cap, tree, answer, bits):
    return dict(
        version=VERSION,
        item=item,
        bits=bits,
        **numeric(field, menus, cap),
        proof=tree,
        result=asdict(answer),
    )


def dumps(value):
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode()


def check(data):
    if data["version"] != VERSION:
        raise ValueError("Unknown format")
    f, menus = instance(data)
    outcome = verify(f, menus, data["cap"], data["proof"], data["bits"])
    if dumps(asdict(outcome)) != dumps(data["result"]):
        raise ValueError("The reported bound was not reproduced")
    return outcome


def read(path):
    with path.open("rb") as stream:
        with zstd.ZstdDecompressor().stream_reader(stream) as source:
            with io.TextIOWrapper(source, encoding="utf-8") as text:
                for line in text:
                    yield json.loads(line)


def main(path):
    with path.open("rb") as data:
        print("SHA256", hashlib.file_digest(data, "sha256").hexdigest(), flush=True)
    by = {}
    seen = set()
    for data in read(path):
        result = check(data)
        cap = data["cap"]
        key = (data["item"], cap)
        if key in seen:
            raise ValueError("Duplicate proof")
        seen.add(key)
        c = by.setdefault(cap, [0, 0, 0])
        c[0] += 1
        c[1] += int(result.exact)
        c[2] += int(result.gap * 200 <= result.full)
    if not seen:
        raise ValueError("No certificates")
    for cap, (n, exact, ok) in sorted(by.items()):
        print(f"{cap} words | {n} checked | {exact} exact | {ok} within 0.5% of full utility")
    return by


if __name__ == "__main__":
    main(Path(sys.argv[1]))
