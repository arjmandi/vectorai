"""Run a raw-source pilot twice. Open only generic model files and unmarked inputs."""

import sys
import tempfile
from pathlib import Path

import mlx.core as mx

from src.cashew import HOME, load
from src.cashew_audit import crosscheck, inspect, serial
from src.cashew_record import Assets, create
from src.cashew_run import serve
from src.guten import check
from src.queue_live import now
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import tokens, write
from .maple_check import model
from .sumac_pairs import reader

PILOT = 13
SEALS = (
    "CASHEW-PLAN",
    "CASHEW-CORE",
    "CASHEW-ASSETS",
    "CASHEW-SERVICE",
    "CASHEW-AUDIT",
    "CASHEW-PILOT-CODE",
    "AMARANTH-CORE",
    "CHERRY-CORE",
    "FIR-DEVICE",
    "MAPLE-CHECK-CODE",
    "MAPLE-FIT",
    "MANGO-CORE",
    "MINT-CORE",
    "QUEUE-LIVE-CODE",
    "SUMAC-CHECK-CODE",
    "SUMAC-NET",
    "SUMAC-SOLVE-TRAINED",
    "YEW-CORE",
    "YEW-DEVICE",
)


def publish(name, r, export):
    if export:
        write(name, [r])
    check([{k: str(v) for k, v in r.items()}] == table(name))
    print(name, r, flush=True)


def run(act):
    check(act in ("export", "verify"))
    mx.set_cache_limit(160 * 1024**2)
    check_seals(*SEALS)
    export = act == "export"
    asset_start = now()
    assets = Assets.load(model, reader)
    asset_cost = now() - asset_start
    docs, queries = load("pilot")
    with tempfile.TemporaryDirectory(dir=HOME) as root:
        start = now()
        record, setup = create(Path(root) / "index", assets.nets, docs)
        prepared = now()
        result = serve(record, assets, queries, tokens, PILOT)
        end = now()
        check(result.metrics["reads"] == PILOT)
        z = result.trace()
        f = HOME / "pilot-run.npz"
        check(export or f.exists())
        sha = save(f, z)
        print("closed", sha, flush=True)
        checks = inspect(z, docs, queries, tokens, PILOT)
        serial_count = serial(result)
        comp = crosscheck(result, record.index)
        details = dict(**checks, serial=serial_count, **comp, sha=sha, bytes=f.stat().st_size)
        print("independent", details, flush=True)
        check(comp["changed"] == comp["different"] == 0 and comp["max_peak_error"] < 1.0e-7)
        check(checks["reads"] == comp["checked"] == serial_count == PILOT)
        publish("cashew_pilot_audit", details, export)
        r = dict(
            assets=asset_cost,
            **setup,
            **result.metrics,
            outer_setup=prepared - start,
            outer_service=end - prepared,
            outer=end - start,
            peak=mx.get_peak_memory(),
        )
        check(r["outer"] >= r["setup"] + r["service"])
        if export:
            write("cashew_pilot_clock", [r])
        else:
            (prev,) = table("cashew_pilot_clock")
            for k, v in r.items():
                if isinstance(v, (str, int)) and k != "peak":
                    check(str(v) == prev[k], k)
        print(act, r, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
