"""One registered panel of complete cased passage records. No quality logs while running."""

import argparse
import json
from time import perf_counter as clock

from drop_data import split
from surface_fit import ROOT
from turn_isolate import worker
from turn_train import RATES
from turn_trial import check, measure, names
from turn_write import MODES, shared

from common import digest, save_json

PIN = ROOT / "turn-lock.json"
FIXED = (
    "turn-registered.md",
    "drop-split.json",
    "surface-fit.json",
    "surface-regions.json",
    "turn-public.json",
    "turn-static.json",
    "turn-neural.json",
)
SOURCES = {
    "qa": "report rate wire direct direct_fit head flow metrics data reader isolate conditional law",
    "surface": "regions fit public observe map reader isolate field wire grade",
    "drop": "data grade pilot planes",
    "turn": "isolate neural neural_fit planes public range reader report run static train trial wire write",
    "repeat": "law",
}
PRIMARY = ("rrse", "verified", "raw_48", "raw_112", "raw_224", "zoom_mean")
DRAWS = 10000
SEED = 554071


def contract():
    files = list(FIXED) + [f"{a}_{b}.py" for a, v in SOURCES.items() for b in v.split()]
    return dict(
        files={k: digest(ROOT / k) for k in files},
        arms=list(MODES),
        rates=list(RATES),
        primary=list(PRIMARY),
        draws=DRAWS,
        seed=SEED,
    )


def lock(create=False):
    target = contract()
    if not PIN.exists():
        if not create:
            raise FileNotFoundError("Run freeze first")
        if (ROOT / "turn-held").exists():
            raise ValueError("Held results already present")
        save_json(PIN, target)
    if json.loads(PIN.read_text()) != target:
        raise ValueError("Frozen plan, calibration or code changed")
    return digest(PIN)


def validate(r, i, b, raw, pin, folder):
    assert (r["i"], r["uid"], r["group"], r["n"], r["questions"]) == (
        i,
        raw["uid"],
        raw["group"],
        raw["n"],
        raw["queries"],
    )
    assert (r["scope"], r["lock"], r["bits"], r["source_bytes"]) == ("held", pin, b, raw["size"])
    check(r, folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=["freeze", "held"])
    parser.add_argument("--bits", type=int, choices=RATES)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    pin = lock(args.scope == "freeze")
    print(pin, flush=True)
    if args.scope == "freeze":
        return
    if not args.bits:
        raise ValueError("Specify a single panel")
    b = args.bits
    models = shared()
    sets, meta = split(models[1])
    held = sets["held"]
    sites = meta["held"]["rows"]
    start = clock()
    with worker() as client:
        for i in range(len(held))[args.start : args.stop]:
            path, folder = names("held", i, b)
            if path.exists():
                validate(json.loads(path.read_text()), i, b, sites[i], pin, folder)
                continue
            r = measure(i, b, held[i], models, client, "held", pin)
            validate(r, i, b, sites[i], pin, folder)
            print(
                "held",
                i + 1,
                len(held),
                b,
                round(r["elapsed_s"], 2),
                round(clock() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
