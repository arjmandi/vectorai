"""Read the smallest additional set needed for the planned resampling experiment."""

import sys
import tempfile
from pathlib import Path

import numpy as np

from src.cashew import HOME, load
from src.cashew_audit import inspect
from src.cashew_queue import CASES, code, reopen
from src.guten import check
from src.pecan_complete import certify, extend, groups, ledger, name, outside, panel, resume
from src.pecan_complete import reopen as extra
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import tokens, write


def complete(z, draws, docs, asks):
    import mlx.core as mx

    from src.cashew_read import Purchase
    from src.cashew_record import Assets, create
    from src.queue_live import now

    from .cashew_pilot import SEALS
    from .maple_check import model
    from .sumac_pairs import reader

    mx.set_cache_limit(160 * 1024**2)
    check_seals(*SEALS)
    assets_start = now()
    assets = Assets.load(model, reader)
    with tempfile.TemporaryDirectory(dir=HOME) as root:
        t = now()
        record, setup = create(Path(root) / "index", assets.nets, docs)
        prepared = now()
        request = record.prepare(asks, assets)
        check(np.array_equal(request.ids, z["ids"]))
        queue = resume(request.reader, z)
        start = now()
        buy = Purchase(record, request, tokens)
        steps = extend(queue, draws, buy)
        end = now()
        e = ledger(queue, steps)
        check(np.array_equal(buy.open, (e["credit"] > 0) & (z["credit"] == 0)))
        check(buy.calls == len(e["asked"]))
        measured = dict(
            asset_time=t - assets_start,
            **setup,
            reconstruct=start - prepared,
            additional=end - start,
            paid=buy.elapsed,
            rest=end - start - buy.elapsed,
            calls=buy.calls,
            pieces=buy.active,
            padded=buy.padded,
            outer=end - t,
            peak=mx.get_peak_memory(),
        )
        return e, measured


def run(key, act):
    check(act in ("export", "verify", "replay"))
    b, s = (int(v) for v in key.split("_"))
    check((b, s) in CASES and key == code(b, s))
    check_seals(
        "PECAN-PLAN",
        "PECAN-CORE",
        "PECAN-GROUPS",
        "PECAN-LIVE-CORE",
        "PECAN-LIVE-CODE",
        "CASHEW-CHECK-PLAN",
        "CASHEW-CHECK-CORE",
        "CASHEW-AUDIT",
        "CASHEW-SERVICE",
        *["CASHEW-CHECK-" + code(k, j).replace("_", "-") for k, j in CASES],
    )
    z = reopen(b, s)
    docs, asks = load("check")
    inspect(z, docs, asks, tokens, b)
    draws = panel(groups(asks), b)
    tag = name(b, s)
    if act != "replay":
        state, work = complete(z, draws, docs, asks)
        check(act == "export" or outside(b, s).exists())
        sha = save(outside(b, s), state)
        if act == "export":
            write(tag + "_clock", [work])
        print("extra", key, work, flush=True)
    else:
        state = extra(b, s)
        sha = table(tag + "_audit")[0]["sha"]
    row = certify(z, state, draws)
    (clock,) = table(tag + "_clock")
    check(int(clock["calls"]) == row["extra"] and int(clock["pieces"]) == row["extra_tokens"])
    for i, j in zip(state["asked"], state["ranked"], strict=True):
        page = docs[z["ids"][i, j]]
        a, c = state["raw"][i, j, :2].astype(int)
        check(0 <= a < c <= len(page) and page[a:c] == page[a:c].strip())
        check(bool(tokens(page[a:c])) == state["nonempty"][i, j])
    record = dict(shuffle=s, **row, sha=sha, bytes=outside(b, s).stat().st_size)
    if act == "export":
        write(tag + "_audit", [record])
    check(table(tag + "_audit") == [{k: str(v) for k, v in record.items()}])
    print(key, act, record, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
