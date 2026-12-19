"""Cold per-collection build and verified service. No grade tables or cached predictions."""

import gc
import sys
import tempfile
from pathlib import Path

import mlx.core as mx

from src import macadamia_time as trial
from src.cashew import HOME, load
from src.guten import check
from src.macadamia_live import Assets
from src.queue_live import now
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import tokens, write
from .macadamia_pilot import SEALS
from .maple_check import model
from .queue_live_run import models, select
from .sumac_pairs import reader


def run_trial(t, assets, legacy, docs, asks, root):
    start = now()
    record, stats = trial.build(root, t, assets, docs)
    built = now()
    product, metrics = trial.serve(t, record, assets, legacy, asks, tokens)
    done = now()
    if t.family == "adaptive":
        product = product.trace()
    z = trial.close_receipt(product, t)
    summary = trial.report(t, z, metrics)
    stats.pop("category", None)
    r = dict(
        policy=t.key,
        family=t.family,
        mode=t.mode,
        index=t.index,
        **stats,
        **summary,
        outer_setup=built - start,
        outer_service=done - built,
        outer=done - start,
        inner=stats["setup"] + summary["internal"],
    )
    check(
        r["outer"] >= r["inner"]
        and r["internal"] <= r["outer_service"]
        and r["setup"] <= r["outer_setup"]
    )
    return z, r, metrics


def single(stage, assets, legacy, panel, rep, slot, t):
    gc.collect()
    with tempfile.TemporaryDirectory(dir=HOME) as root:
        z, r, metrics = run_trial(t, assets, legacy, *panel, Path(root) / "fresh")
        details = dict(rep=rep, slot=slot, **r)
        if rep != 0:
            f = trial.archive(stage, rep, t)
            sha = save(f, z)
            details.update(sha=sha, bytes=f.stat().st_size)
        print(
            stage,
            rep,
            slot,
            t.key,
            r["n"],
            r["calls"],
            r["padded"],
            round(r["outer"], 5),
            flush=True,
        )
        return details, [
            dict(rep=rep, slot=slot, policy=t.key, metric=k, value=v) for k, v in metrics.items()
        ]


def emit(label, stage, data):
    name = "macadamia_" + stage + "_time_" + label
    write(name, data)
    check(table(name) == [{k: str(v) for k, v in row.items()} for row in data])


def run(stage):
    check(stage in ("pilot", "check"))
    check_seals(
        *SEALS,
        "MACADAMIA-TIME-PLAN",
        "MACADAMIA-TIME-CORE",
        "MACADAMIA-TIME-CODE",
        "MACADAMIA-DELTA",
        "CASHEW-CHECK-CORE",
        "QUEUE-LIVE-CODE",
    )
    if stage == "check":
        check_seals("MACADAMIA-TIME-PILOT", "MACADAMIA-TIME-PILOT-AUDIT")
    mx.set_cache_limit(160 * 1024**2)
    cold = load(stage)
    small = load("pilot")
    if stage == "check":
        check(not set(small[0]) & set(cold[0]) and not set(small[1]) & set(cold[1]))
    solver = select()
    start = now()
    assets = Assets.load(model, reader)
    current = now()
    duplicate, *legacy = models(solver)
    del duplicate
    older = now()
    warm = []
    for slot, t in enumerate(trial.order(0), 1):
        a, b = single(stage, assets, legacy, small, 0, slot, t)
        warm.append(a)
    ready = now()
    records = []
    detail = []
    for rep in (1, 2):
        for slot, t in enumerate(trial.order(rep), 1):
            a, b = single(stage, assets, legacy, cold, rep, slot, t)
            records.append(a)
            detail.extend(b)
    end = now()
    check(len(records) == 62 and len(warm) == 31)
    emit(
        "setup",
        stage,
        [
            dict(
                solver=solver,
                assets=current - start,
                legacy=older - current,
                warm=ready - older,
                measurement=end - ready,
                peak=mx.get_peak_memory(),
            )
        ],
    )
    emit("warm", stage, warm)
    emit("runs", stage, records)
    emit("details", stage, detail)


if __name__ == "__main__":
    run(*sys.argv[1:])
