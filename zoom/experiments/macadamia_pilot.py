"""Rebuild two source records from scratch. No other predictions or grades are read."""

import sys
import tempfile
from pathlib import Path

import mlx.core as mx

from src.cashew import HOME, load
from src.guten import check
from src.macadamia_audit import path, validate
from src.macadamia_live import Assets, build, serve
from src.macadamia_work import TRIALS
from src.queue_live import now
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .cashew_pilot import SEALS as CACHED
from .common import tokens, write
from .maple_check import model
from .sumac_pairs import reader

SEALS = (
    *CACHED,
    "MACADAMIA-PLAN",
    "MACADAMIA-READ-PLAN",
    "MACADAMIA-CORE",
    "MACADAMIA-DEVICE",
    "MACADAMIA-AUDIT",
    "MACADAMIA-PILOT-CODE",
)


def close(stage, name, mode, z, docs, export):
    dest = path(stage, name, mode)
    check(export or dest.exists())
    sha = save(dest, z)
    a, b = validate(z, name, docs)
    return dict(
        policy=name,
        mode=mode,
        n=len(z["ids"]),
        calls=a,
        compact=b,
        sha=sha,
        bytes=dest.stat().st_size,
    )


def publish(name, rows, export):
    if export:
        write(name, rows)
    for r, s in zip(rows, table(name), strict=True):
        check(set(s) == set(r))
        for key, value in r.items():
            if isinstance(value, (int, str)):
                check(s[key] == str(value), key)


def run(action):
    check(action in ("export", "verify"))
    mx.set_cache_limit(160 * 1024**2)
    check_seals(*SEALS)
    export = action == "export"
    docs, asks = load("pilot")
    check(len(asks) == 17)
    start = now()
    assets = Assets.load(model, reader)
    print("assets", now() - start, flush=True)
    records, clocks, receipts = [], [], []
    for kind in ("plain", "eager"):
        with tempfile.TemporaryDirectory(dir=HOME) as root:
            a = now()
            record, setup = build(Path(root) / "index", assets, docs, kind)
            b = now()
            setup.pop("category", None)
            check(setup["setup"] <= b - a)
            records.append(dict(kind=kind, **setup, outer=b - a))
            print("record", records[-1], flush=True)
            for name, mode in TRIALS:
                if (kind == "eager") != (mode == "eager"):
                    continue
                a = now()
                replies, z, c = serve(name, mode, record, assets, asks, tokens)
                outer = now() - a
                check(len(replies) == c["n"] == len(asks) and outer >= c["service"])
                stamp = close("pilot", name, mode, z, docs, export)
                check(stamp["calls"] == c["reads"] and stamp["compact"] == c["compact"])
                receipts.append(stamp)
                clocks.append(dict(**c, outer=outer))
                print(
                    "closed",
                    name,
                    mode,
                    c["reads"],
                    c["compact"],
                    c["rebuilt"],
                    stamp["sha"],
                    flush=True,
                )
            del record
    check(len(clocks) == len(TRIALS))
    publish("macadamia_pilot_records", records, export)
    publish("macadamia_pilot_cost", clocks, export)
    publish("macadamia_pilot_checks", receipts, export)


if __name__ == "__main__":
    run(*sys.argv[1:])
