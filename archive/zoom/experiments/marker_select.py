"""Choose thresholds and one control using the same nested development folds."""

import json

import numpy as np

from src.clause_data import read
from src.clean_rule import choose_threshold
from src.marker_channel import POST, PRIORS
from src.marker_plan import ALTERNATIVES, UNITS, all_plans, panels, random_plan
from src.opinion_buy import order

from .common import write
from .marker_fit import DEV, SPEC, stored
from .marker_inputs import cache


def training():
    b = read("dev")
    lab = b.marks().marked.ravel()
    prep = stored(cache("dev"))
    predictions = stored(DEV)
    groups = panels(b, prep, order(b.text))
    records = []
    curves = []
    options = []
    for base in PRIORS:
        raw = predictions[base]
        reads, shown, price, steps, trace = all_plans(groups, prep, predictions, base, 8)
        curves.extend(dict(prior=base, **r) for r in steps)
        for representation in POST:
            posterior = predictions[
                "continuous" if representation == "continuous" else base + "_binned"
            ]
            control = {}
            for name in (*UNITS, "none", "all"):
                if name in UNITS:
                    visible = shown[name]
                    spend = int(reads[name].sum())
                elif name == "all":
                    visible = np.ones(len(lab), bool)
                    spend = len(prep["text"])
                else:
                    visible = np.zeros(len(lab), bool)
                    spend = 0
                x = np.where(visible, posterior, raw)
                tau, score = choose_threshold(lab, x)
                control[name] = score, float(tau)
                records.append(
                    dict(
                        prior=base,
                        update=representation,
                        method=name,
                        tau=tau,
                        f1=score,
                        windows=spend,
                        markers=visible.sum(),
                    )
                )
            good = max(ALTERNATIVES, key=lambda k: control[k][0])
            spec = dict(
                prior=base,
                update=representation,
                best=good,
                thresholds={k: t for k, (_, t) in control.items()},
            )
            options.append((control["primary"][0], spec))
    _, winner = max(options, key=lambda r: r[0])
    method = winner["prior"]
    kind = winner["update"]
    before = predictions[method]
    after = predictions["continuous" if kind == "continuous" else method + "_binned"]
    scores = []
    total = 0
    hits = 0
    for i in range(32):
        readout, revealed = random_plan(groups, len(prep["text"]), len(lab), 8, 9981 + i)
        scores.append(np.where(revealed, after, before))
        total += int(readout.sum())
        hits += int(revealed.sum())
    tau, quality = choose_threshold(np.tile(lab, len(scores)), np.concatenate(scores))
    records.append(
        dict(
            prior=method,
            update=kind,
            method="random",
            tau=tau,
            f1=quality,
            windows=total / 32,
            markers=hits / 32,
        )
    )
    winner["thresholds"]["random"] = float(tau)
    write("marker_choice", records)
    write("marker_certificate_dev", curves)
    content = json.dumps(winner, indent=2, allow_nan=False) + "\n"
    if SPEC.exists() and SPEC.read_text() != content:
        raise ArithmeticError("Frozen choice changed")
    SPEC.write_text(content)
    print(method, kind, winner["best"])
    for z in records:
        if z["prior"] == method and z["update"] == kind:
            print(z["method"], round(z["tau"], 5), round(z["f1"], 6), z["windows"], z["markers"])


if __name__ == "__main__":
    training()
