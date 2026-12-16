"""Run, resume, and reverify the locked story panel. This program never requests labels."""

import argparse
from time import perf_counter

from src.folio_handles import references
from src.folio_run import device, table
from src.horizon_check import check
from src.horizon_run import reader_models, run
from src.horizon_store import HOME, label, paths, read, save
from src.velocity_store import check_seals

from .velocity_one import read_tails
from .velocity_select import load_models


def verify_files(stage):
    names = [
        "HORIZON-PLAN",
        "HORIZON-TRIAL-CODE",
        "FOLIO-INPUTS",
        "FOLIO-SERVICE-CODE",
        "FOLIO-READ-CODE",
        "FOLIO-FIT-CODE",
        "MATCH-FIT-CODE",
        "MATCH-PACK-CODE",
        "MATCH-SERVICE-CODE",
        "MATCH-PICK-CODE",
        "MATCH-LOCAL-CODE",
        "MATCH-LAW",
        "MATCH-DRIFT-CODE",
        "BARY-TRIAL-CODE",
        "BARY-CHECK-CODE",
        "VELOCITY-TRAIN-CODE",
        "VELOCITY-FIT-CODE",
        "VELOCITY-LIVE-CODE",
        "VELOCITY-FIT",
        "VELOCITY-ONE",
        "VELOCITY-CHECK",
    ]
    if stage in ("dev", "verify"):
        names.extend(["HORIZON-PILOT", "HORIZON-GRADE-PLAN", "HORIZON-GRADE-CODE"])
    if stage == "verify":
        names.append("HORIZON-PANEL")
    check_seals(*names)


def readers():
    before = perf_counter()
    gates, _ = load_models()
    data = read_tails()
    models = reader_models(gates, data)
    return models, perf_counter() - before


def visit(group, stage, models, launch, *, home=HOME, loader=device, executor=run, verifier=check):
    net = None
    ledger = []
    checks = []
    services = []
    for ref, short in group:
        stamp = paths(ref, short, home)[2]
        name = label(ref, short)
        if not stamp.exists():
            if stage == "verify":
                raise ValueError("Missing sealed article " + name)
            opening = 0.0
            if net is None:
                net, opening = loader()
            x, values = executor(net, ref, models, short=short, opening=opening, launch=launch)
            launch = 0.0
            save(ref, x, values, home)
            del x, values
        x, states, rec = read(ref, short, home)
        _, _, info, account, _ = verifier(x, states, ref, models)
        ledger.append(rec)
        checks.append(dict(code=name, **info))
        services.extend(dict(code=name, **v) for v in account)
        print("verified", name, rec["sha256"], round(x["seconds"], 3), flush=True)
        del x, states
    return ledger, checks, services


def sequence(stage, until):
    if stage == "pilot":
        if until:
            raise ValueError("Pilot uses both fixed training runs")
        ref = references("train")[0]
        return [(ref, True), (ref, False)]
    if stage not in ("dev", "verify"):
        raise ValueError("Unexpected stage")
    if not until:
        until = 86
    if not 1 <= until <= 86 or stage == "verify" and until != 86:
        raise ValueError("Invalid evaluation endpoint")
    return [(v, False) for v in references("dev")[:until]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "dev", "verify"])
    parser.add_argument("--until", type=int, default=0)
    args = parser.parse_args()
    verify_files(args.stage)
    models, price = readers()
    group = sequence(args.stage, args.until)
    results = visit(group, args.stage, models, price)
    if args.stage == "dev" and len(group) < 86:
        print("saved through", len(group), flush=True)
        return
    if args.stage == "verify":
        import csv

        from src.folio_data import ROOT

        for tag, rows in zip(("inventory", "checks", "service"), results, strict=True):
            with (ROOT / f"results/folio_horizon_{tag}.csv").open() as f:
                before = list(csv.DictReader(f))
            if before != [{k: str(v) for k, v in row.items()} for row in rows]:
                raise ArithmeticError("Changed sealed inventory: " + tag)
        print("all sealed checks reproduced", len(group), flush=True)
        return
    stem = "horizon_pilot" if args.stage == "pilot" else "horizon"
    for tag, rows in zip(("inventory", "checks", "service"), results, strict=True):
        table(stem + "_" + tag, rows)
    print("sealed inputs", len(group), sum(z["n"] for z in results[0]), flush=True)


if __name__ == "__main__":
    main()
