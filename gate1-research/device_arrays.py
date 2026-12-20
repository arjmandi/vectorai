"""Identify the first differing public training arrays in two independent fits."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from common import digest, save_json


def part(a, b):
    if (
        (a.shape, a.dtype) != (b.shape, b.dtype)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Incompatible arrays")
    x = a.astype(np.float64)
    y = b.astype(np.float64)
    return dict(
        shape=list(a.shape),
        bytes=a.nbytes,
        identical=a.tobytes() == b.tobytes(),
        different=int(np.count_nonzero(a != b)),
        elements=a.size,
        max_abs=float(np.max(np.abs(x - y))),
        rms=float(np.mean((x - y) ** 2) ** 0.5),
        original=hashlib.sha256(a.tobytes()).hexdigest(),
        refit=hashlib.sha256(b.tobytes()).hexdigest(),
    )


def check(first, second):
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        if a.files != b.files:
            raise ValueError("Different keys")
        items = {k: part(a[k], b[k]) for k in a.files}
        order = [k for k in a.files if not items[k]["identical"]]
        conflicts = sum(items[k]["different"] for k in order)
        q = a["basis"].astype(np.float64)
        r = b["basis"].astype(np.float64)
        match = np.abs(q.T @ r)
        return dict(
            original=digest(first),
            independent=digest(second),
            members=len(items),
            different=len(order),
            elements_changed=conflicts,
            first_changed=order[0] if order else None,
            identical_value_bytes=sum(x["bytes"] for x in items.values() if x["identical"]),
            matched_axes=int(np.sum(match.argmax(1) == np.arange(len(match)))),
            lowest_cosine=float(match.diagonal().min()),
            details=items,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    report = check(a.first, a.second)
    save_json(a.dest, report)
    for k in (
        "members",
        "different",
        "first_changed",
        "elements_changed",
        "identical_value_bytes",
        "matched_axes",
        "lowest_cosine",
    ):
        print(k, report[k])
