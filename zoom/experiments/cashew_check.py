"""A new collection write and complete, uncached delivery per requested budget and rule."""

import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

from src.cashew import HOME, load
from src.cashew_audit import inspect, serial
from src.cashew_queue import CASES, code, name, path, permutation, service
from src.cashew_record import Assets, create
from src.cherry import bid
from src.guten import check
from src.queue_live import now
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .cashew_pilot import SEALS, publish
from .common import tokens, write
from .maple_check import model
from .sumac_pairs import reader


def run(key, action):
    check(action in ("export", "verify"))
    b, s = (int(v) for v in key.split("_"))
    check((b, s) in CASES and key == code(b, s))
    check_seals(
        *SEALS, "CASHEW-PILOT", "CASHEW-CHECK-PLAN", "CASHEW-CHECK-CORE", "CASHEW-CHECK-CODE"
    )
    export = action == "export"
    mx.set_cache_limit(160 * 1024**2)
    start = now()
    assets = Assets.load(model, reader)
    base = now() - start
    docs, asks = load("check")
    f = path(b, s)
    with tempfile.TemporaryDirectory(dir=HOME) as root:
        t = now()
        record, setup = create(Path(root) / "index", assets.nets, docs)
        prepared = now()
        result = service(record, assets, asks, tokens, b, s)
        done = now()
        z = result.trace()
        check(export or f.exists())
        sha = save(f, z)
        print("sealed", key, sha, flush=True)
        checks = inspect(z, docs, asks, tokens, b)
        check(np.array_equal(z["offers"], bid(z["score"])[permutation(len(asks), s)]))
        serial_count = serial(result)
        check(checks["reads"] == serial_count == b)
        stat = dict(
            allowance=b, shuffle=s, **checks, serial=serial_count, sha=sha, bytes=f.stat().st_size
        )
        publish(name(b, s) + "_audit", stat, export)
        r = dict(
            shuffle=s,
            assets=base,
            **setup,
            **result.metrics,
            outer_setup=prepared - t,
            outer_service=done - prepared,
            outer=done - t,
            peak=mx.get_peak_memory(),
        )
        check(r["outer"] >= r["setup"] + r["service"])
        file = name(b, s) + "_clock"
        if export:
            write(file, [r])
        else:
            (prev,) = table(file)
            for k, v in r.items():
                if isinstance(v, (str, int)) and k != "peak":
                    check(str(v) == prev[k], k)
        print(key, action, r, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
