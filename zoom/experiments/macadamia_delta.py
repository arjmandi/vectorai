"""Reopen all independently served direct answers before comparing them to the archive."""

import sys

import numpy as np

from src.cashew import load
from src.guten import check
from src.macadamia_audit import compare, originals, path
from src.macadamia_work import TRIALS
from src.sumac_data import table
from src.tulip import digest
from src.velocity_store import check_seals

from .common import write


def recover(stage, receipts):
    out = {}
    for row in receipts:
        pair = row["policy"], row["mode"]
        check(pair not in out and pair in TRIALS)
        f = path(stage, *pair)
        check(digest(f) == row["sha"] and f.stat().st_size == int(row["bytes"]))
        with np.load(f) as z:
            out[pair] = dict(z)
        check(len(out[pair]["plan"]) == int(row["n"]))
    check(set(out) == set(TRIALS))
    return out


def variants(name, a, b, docs):
    def delta(k, stop=None):
        x, y = a[k], b[k]
        if stop is not None:
            x, y = x[..., :stop], y[..., :stop]
        check(x.shape == y.shape)
        return int((x != y).reshape(len(x), -1).any(1).sum())

    def mx(k):
        return float(np.max(np.abs(a[k].astype(float) - b[k])))

    def words(z):
        return [docs[k][left:right] for k, left, right in z["tags"][:, :3]]

    check(delta("plan") == 0)
    return dict(
        policy=name,
        n=len(a["plan"]),
        ranked=delta("ids"),
        leader=delta("lead"),
        scores=delta("p"),
        max_score=mx("p"),
        order=delta("order"),
        full=delta("raw", 2),
        raw=delta("raw"),
        max_raw=mx("raw"),
        peak=delta("peak"),
        max_peak=mx("peak"),
        requested=delta("needed"),
        proposal=delta("compact"),
        rating=delta("reliability"),
        max_rating=mx("reliability"),
        final=delta("choice"),
        location=delta("tags", 3),
        words=sum(x != y for x, y in zip(words(a), words(b), strict=True)),
    )


def audit(stage, records):
    docs, queries = load(stage)
    bank = recover(stage, records)
    index, expected = originals(stage, docs)
    check(len(index) == len(queries))
    rows = []
    diff = []
    for name, mode in TRIALS:
        z = bank[name, mode]
        row = compare(z, name, mode, index, expected, docs)
        rows.append(row)
        if mode == "eager":
            diff.append(variants(name, z, bank[name, "demand"], docs))
        print(row, flush=True)
    return rows, diff


def run(op):
    check(op in ("export", "verify"))
    check_seals(
        "MACADAMIA-PILOT",
        "MACADAMIA-DELTA-CODE",
        "MACADAMIA-AUDIT",
        "MACADAMIA-DEVICE",
        "MACADAMIA-CORE",
    )
    rows, diff = audit("pilot", table("macadamia_pilot_checks"))
    for name, values in (("macadamia_pilot_drift", rows), ("macadamia_pilot_variants", diff)):
        if op == "export":
            write(name, values)
        check([{k: str(v) for k, v in r.items()} for r in values] == table(name))
        print(name, len(values), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
