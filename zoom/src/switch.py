"""Matched attribution on the CASHEW queue, without altering the release reader."""

import csv
import io
from pathlib import Path

import numpy as np

from .cashew import Parameters
from .data import CACHE, RESULTS
from .guten import check
from .sumac import MODES
from .sumac_data import table
from .tulip import digest, save

HOME = CACHE / "switch"
FIRST = ("solve", "direct", "step")
CASES = tuple((m, 0) for m in FIRST) + tuple((m, 1) for m in FIRST[::-1])
BUDGET = 1535
STUDY = "switch_"
KEYS = ("ids", "leader", "prior", "rank", "cost", "p")


def order(rep):
    check(rep in (1, 2))
    return CASES if rep == 1 else CASES[::-1]


def key(mode, s):
    check((mode, s) in CASES)
    return mode + "_s" + str(s)


def publish(stem, items, export):
    check(items and isinstance(items, list))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=items[0], lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    blob = buf.getvalue().encode()
    file = RESULTS / f"{STUDY}{stem}.csv"
    if export:
        with file.open("xb") as f:
            f.write(blob)
    check(file.read_bytes() == blob, "different report for " + stem)


def archive(stem, data, export, folder=HOME):
    path = Path(folder) / (stem + ".npz")
    check(path.exists() != export, "cache state differs from requested action")
    return save(path, data)


def open_archive(stem, h, folder=HOME):
    path = Path(folder) / (stem + ".npz")
    check(digest(path) == h, stem)
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def parameters(mode):
    rows = table(STUDY + "fit")
    check([r["mode"] for r in rows] == list(MODES))
    (r,) = [r for r in rows if r["mode"] == mode]
    saved = open_archive("fit_" + mode, r["sha"])
    check(set(saved) == {"center", "scale", "beta"})
    return Parameters.make(
        dict(saved, **dict(zip(("true", "false"), Parameters.load().law, strict=True)))
    )


def packet(mode, s, extra=False):
    tag = key(mode, s)
    name = ("audit_" if extra else "service_") + tag
    (r,) = table(STUDY + name)
    check(r["mode"] == mode and int(r["shuffle"]) == s)
    return open_archive(name, r["sha"])


def movement(x, y):
    n = len(x["depth"])
    check(
        n == len(y["depth"]) and all(np.array_equal(x[k], y[k]) for k in KEYS), "different search"
    )
    changed = x["depth"] != y["depth"]
    answer = (x["tags"][:, :3] != y["tags"][:, :3]).any(1)
    a = x["credit"] > 0
    b = y["credit"] > 0
    check(
        a.sum() == b.sum()
        and np.array_equal(a.sum(1), x["depth"])
        and np.array_equal(b.sum(1), y["depth"])
    )
    return dict(
        n=n,
        leader_changes=int((x["leader"] != y["leader"]).sum()),
        proposal_changes=int((x["endpoints"] != y["endpoints"]).any(1).sum()),
        confidence_changes=int((x["score"] != y["score"]).sum()),
        mean_abs_confidence=float(np.mean(abs(x["score"] - y["score"]))),
        depth_changes=int(changed.sum()),
        calls_replaced=int((a & ~b).sum()),
        source_changes=int((x["tags"][:, 0] != y["tags"][:, 0]).sum()),
        interval_changes=int(answer.sum()),
        moved=int((answer & changed).sum()),
        same=int((answer & ~changed).sum()),
        overlap=int((a & b).sum()),
        common_full_span_changes=int(
            np.any(x["raw"][a & b, :2] != y["raw"][a & b, :2], axis=1).sum()
        ),
    )
