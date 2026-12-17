"""Choose on 20 training stories. The calibrated protections of earlier work do not transfer."""

import json
from time import perf_counter as clock

import numpy as np

from src.council import FITS, NAMES, STEPS, TARGETS, features, fit, proposals, scale
from src.council_routes import GOALS, key, ref, select
from src.crest import ensure
from src.folio_data import digest
from src.velocity_fit import DEPTHS
from src.velocity_store import check_seals

from .council_inputs import FOLDER, LOCAL, data, entries, write
from .velocity_select import load_models

MODEL = LOCAL / "voters.npz"
CHOICE = FOLDER / "council_choice.json"


def freeze(choice):
    ensure(not CHOICE.exists())
    text = json.dumps(choice, sort_keys=True, allow_nan=False, indent=2)
    CHOICE.write_text(text + "\n")
    ensure(json.loads(CHOICE.read_text()) == choice)


def readout():
    check_seals("COUNCIL-FIT", "COUNCIL-CHOICE")
    choice = json.loads(CHOICE.read_text())
    sha = digest(MODEL.read_bytes())
    ensure(choice["sha"] == sha == entries("fit")[0]["sha"])
    with np.load(MODEL, allow_pickle=False) as archive:
        return choice, {k: archive[k] for k in archive.files}


def optimize(fit_data):
    z = fit_data["scores"]
    params = {"scale": scale(z)}
    x, _ = features(z, params["scale"])
    ledger = []
    for mode in FITS:
        for target in TARGETS:
            name = mode + "_" + target
            t = clock()
            params[name], row = fit(x, fit_data[target], mode)
            ledger.append(dict(method=name, **row, seconds=clock() - t))
            print(name, row, flush=True)
    return params, ledger


def choose(p, params, gates):
    baseline = ref(p)
    rules = {}
    winners = {}
    table = []
    for a in proposals(p["scores"], params, gates):
        ensure(a.name not in rules)
        rules[a.name] = {}
        for v in select(p, a):
            g = v["goal"]
            rules[a.name][g] = {"start": v["start"], "cut": v["cut"]}
            compare = key(g, v, baseline)
            if g not in winners or compare < winners[g][0]:
                winners[g] = compare, a.name
            table.append(
                dict(
                    **v,
                    begin=DEPTHS[v["start"]] if v["start"] < STEPS else 36,
                    n=baseline["n"],
                    difficult=baseline["difficult"],
                    native=baseline["ops"],
                    ratio=baseline["ops"] / v["ops"],
                )
            )
    ensure(tuple(rules) == NAMES and set(winners) == set(GOALS))
    return dict(
        rules=rules, selected={k: v[1] for k, v in winners.items()}, baseline=baseline
    ), table


def main():
    check_seals("COUNCIL-INPUTS", "COUNCIL-TRAIN", "COUNCIL-LAW", "COUNCIL-PLAN", "COUNCIL-TRAINER")
    ensure(not MODEL.exists() and not CHOICE.exists())
    gates, _ = load_models()
    params, ledger = optimize(data("fit"))
    np.savez(MODEL, **params)
    with np.load(MODEL, allow_pickle=False) as v:
        ensure(all(np.array_equal(w, v[k]) for k, w in params.items()))
    key = digest(MODEL.read_bytes())
    write("fit", [dict(**r, sha=key) for r in ledger])
    choice, result = choose(data("val"), params, gates)
    write("val", result)
    freeze(dict(**choice, sha=key))
    print("chosen", choice["selected"], flush=True)


if __name__ == "__main__":
    main()
