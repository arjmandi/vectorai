"""Training inputs only. Count windows and certify source coordinates and BPE joins."""

import hashlib
from collections import Counter

import numpy as np

from src.enumeration import fingerprint, records
from src.tally_data import batch, divide, encode, ordering, verify_base
from src.vertex_study import verify

from .common import write
from .enumeration_fetch import verify as check_source


def inputs(data, audit=False):
    items = []
    for i, r in enumerate(data):
        try:
            a = encode(r.x, verify=audit)
        except (ValueError, ArithmeticError) as e:
            raise RuntimeError(f"Encoding error on request {i}") from e
        items.append(a)
    return items


def report(key, data):
    sizes = Counter()
    enc = inputs(data, True)
    windows = Counter()
    layout = hashlib.sha256()
    for r, a in zip(data, enc, strict=True):
        lens = [len(s) for s in a.pieces]
        sizes.update(
            words=len(r.x.words), windows=len(lens), tokens=sum(lens), questions=a.offset - 3
        )
        windows[len(lens)] += 1
        for seq in (*a.pieces, a.owner, a.first, a.last):
            layout.update(np.array([len(seq)], "<u8").tobytes())
            layout.update(seq.astype("<i4", copy=False).tobytes())
    for group in ordering(enc):
        sizes["steps"] += 1
        for g in divide(enc, group):
            a = batch([enc[i] for i in g])
            if int(a.valid.sum()) != sum(len(data[i].x.words) for i in g):
                raise ArithmeticError("Batch dropped a source word")
            sizes.update(micro=1, padded=a.visible.size)
            sizes["max_micro"] = max(sizes["max_micro"], a.visible.size)
    stats = dict(
        split=key,
        requests=len(data),
        sources=len({fingerprint(r.x.words) for r in data}),
        **sizes,
        max_windows=max(windows),
        longest=max(len(r.x.words) for r in data),
        max_width=max(a.work()[0] for a in enc),
        sha256=layout.hexdigest(),
    )
    print(key, len(data), dict(sizes), flush=True)
    return stats, [dict(split=key, windows=n, requests=windows[n]) for n in sorted(windows)]


def main():
    verify("TALLY-PLAN.sha256")
    check_source("MultiSpanQA_expand_data.zip")
    verify_base()
    data = list(records("train", labeled=False))
    sizes = []
    windows = []
    for held, name, n in ((False, "fit", 14116), (True, "reserve", 1574)):
        subset = [r for r in data if r.x.held == held]
        if len(subset) != n:
            raise ArithmeticError("Changed split")
        row, counts = report(name, subset)
        sizes.append(row)
        windows.extend(counts)
    write("tally_sizes", sizes)
    write("tally_windows", windows)


if __name__ == "__main__":
    main()
