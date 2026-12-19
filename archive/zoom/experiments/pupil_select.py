"""Fit price and count settings with reserve labels only. Output physical, not slot, depth."""

import csv
from dataclasses import asdict

from src.data import RESULTS
from src.edge_data import digest
from src.pupil_data import STAGES, outputs, weights
from src.pupil_law import MODES
from src.tally_choice import Decision
from src.tally_data import STAGES as SLOTS
from src.tally_io import load
from src.vertex_study import verify

from .common import write
from .tally_select import choose, data_for

DEPTH = dict(zip(SLOTS, STAGES, strict=True))
SLOT = {v: k for k, v in DEPTH.items()}
FAMILIES = ("count", "ordinary", "head", "path", "ablate")


def table(suffix):
    with (RESULTS / f"pupil_{suffix}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def ready(kind):
    if kind not in MODES:
        raise ValueError("Unknown configuration")
    for tag in ("TEST", "CHOICE-CODE", "FIT-CODE", "FIT-" + kind.upper()):
        verify(f"PUPIL-{tag}.sha256")
    rows = table("fit_" + kind)
    if [int(v["epoch"]) for v in rows] != [1, 2, 3, 4] or any(v["kind"] != kind for v in rows):
        raise ValueError("Wrong set of epochs")
    return rows[-1]


def read(data, split, kind):
    row = ready(kind)
    if split == "valid":
        verify(f"PUPIL-VALID-{kind.upper()}.sha256")
        (observed,) = table("observed_" + kind)
        if observed["model_hash"] != row["model_hash"]:
            raise ValueError("Observation uses another model")
        row = observed
    if row["observed"] != split or digest(weights(kind, 4)) != row["model_hash"]:
        raise ValueError("Wrong observation")
    return load(outputs(split, kind, 4), data, row["model_hash"], row["output_hash"])


def frozen(kind):
    verify(f"PUPIL-CHOICE-{kind.upper()}.sha256")
    out = {}
    for row in table("settings_" + kind):
        if row["kind"] != kind or row["name"] != row["family"] + row["depth"]:
            raise ValueError("Wrong setting")
        row["depth"] = SLOT[int(row["depth"])]
        out[row["name"]] = Decision.parse(row)
    if set(out) != {f + str(n) for n in STAGES for f in FAMILIES} or any(
        d.epoch != 4 for d in out.values()
    ):
        raise ArithmeticError("Expected five methods per depth")
    return out


def select(kind):
    data = data_for("reserve")
    raw = read(data, "reserve", kind)
    audit = []
    final = []
    settings = []
    for stage in SLOTS:
        result, details = choose(data, raw, 4, stage)
        depth = DEPTH[stage]
        details["depth"] = depth
        audit.append(dict(kind=kind, **details))
        for family, v in result.items():
            item = v.row()
            item["depth"] = depth
            final.append(dict(kind=kind, family=family, **item))
        for family in FAMILIES:
            d = result["count"].dec.ablate() if family == "ablate" else result[family].dec
            row = asdict(d)
            row["depth"] = depth
            settings.append(dict(kind=kind, family=family, name=family + str(depth), **row))
    write("pupil_sweep_" + kind, audit)
    write("pupil_reserve_" + kind, final)
    write("pupil_settings_" + kind, settings)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=MODES)
    select(parser.parse_args().kind)
