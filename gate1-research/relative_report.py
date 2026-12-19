"""Paired, exploratory analysis of the common measurement menus."""

import json

import numpy as np
from qa_report import draws, gain
from relative_development import CAP, MENU, MODES
from surface_fit import ROOT

from common import save_csv, save_json

NAMES = [f"{d}-{k}" for d, k in MENU]
SELECTORS = {
    "all": NAMES,
    "plain": [x for x in NAMES if x.endswith("plain")],
    "spread": [x for x in NAMES if x.endswith("spread")],
}


def load():
    docs = json.loads((ROOT / "relation-blocks.json").read_text())["dev"]["rows"]
    seq = []
    for i, doc in enumerate(docs):
        r = json.loads((ROOT / "relative-development" / f"{i:02}.json").read_text())
        assert (r["i"], r["uid"], r["n"], r["cap"]) == (i, doc["uid"], doc["n"], CAP)
        assert set(r["arms"]) == set(NAMES)
        for stage in r["arms"].values():
            assert set(stage["results"]) == set(MODES)
            for v in stage["results"].values():
                assert len(set(v["sites"])) == len(v["sites"])
        seq.append(r)
    return seq


def best(r, options):
    def item(option):
        arm, method = option
        z = r["arms"][arm]["results"][method]
        return z["objective"], z["nll"]

    return min(options, key=item)


def main():
    seq = load()
    w = draws(np.arange(len(seq)), 78261)
    n = w @ np.array([r["n"] for r in seq])
    values = {}
    counts = []
    chosen = {}
    groups = {**{a: [a] for a in NAMES}, **SELECTORS}
    direct = [m for m in MODES if m != "field"]
    for group, names in groups.items():
        for label in (*MODES, "selector"):
            options = [(a, b) for a in names for b in (direct if label == "selector" else (label,))]
            picks = [best(r, options) for r in seq]
            key = f"{group}/{label}"
            errors = np.array(
                [
                    len(r["arms"][a]["results"][b]["sites"])
                    for (a, b), r in zip(picks, seq, strict=True)
                ]
            )
            costs = sum(sum(r["arms"][a]["results"][b]["seconds"] for a, b in options) for r in seq)
            values[key] = 100 * (1 - w @ errors / n)
            chosen[key] = picks
            counts.append(
                dict(
                    policy=key,
                    n=int(n[0]),
                    correct=int(n[0] - errors.sum()),
                    exact=int((errors == 0).sum()),
                    pct=values[key][0],
                    inference_s=costs,
                )
            )
    contrasts = []

    def add(tag, method, rivals):
        contrasts.append((tag, method, rivals))

    for group in groups:
        add("matched", group + "/field", [group + "/" + d for d in (*direct, "selector")])
    add("strongest", "all/field", [a for a in values if not a.endswith("/field")])
    for m in ("field", "selector"):
        add("smaller batches", "128-plain/" + m, ["2-plain/" + m])
        add("relative vs individual", "spread/" + m, ["plain/" + m])
        for div in (2, 128):
            add("shared final signs", f"{div}-spread/{m}", [f"{div}-individual/{m}"])
    contrast = [
        dict(contrast=t, **gain(values, method, rivals, 1, len(contrasts)))
        for t, method, rivals in contrasts
    ]
    save_csv(ROOT / "relative-development.csv", counts)
    save_csv(ROOT / "relative-checks.csv", contrast)
    save_json(
        ROOT / "relative-selection.json",
        dict(
            choices=chosen,
            source_n=len(seq),
            bytes=CAP * len(seq),
            seed=78261,
            comparisons=len(contrasts),
            outside=sum(r["outside"] for r in seq),
            elapsed_s=sum(r["elapsed_s"] for r in seq),
            inverse_errors=sum(r["inverse_errors"] for r in seq),
        ),
    )
    print(len(seq), len(contrasts), sum(r["passes"] for r in contrast))


if __name__ == "__main__":
    main()
