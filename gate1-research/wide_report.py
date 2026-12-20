"""Paired first-choice contrasts on the fixed 20 development versions."""

import json

import numpy as np
from contrast_build import ARMS, read_spec
from qa_report import draws, gain
from scope_sources import VERSIONS
from surface_fit import ROOT

from common import save_csv

SEED = 111360


def main():
    data = json.loads((ROOT / "wide-audit.json").read_text())
    rows = {(r["i"], r["version"], r["method"]): r for r in data["rows"]}
    cases = read_spec()
    if data["packets"] != len(rows) or len(rows) != len(ARMS) * 5 * len(VERSIONS):
        raise ValueError("Incomplete panel")
    w = draws([r["group"] for r in cases], SEED)
    scores = {}
    for arm in ARMS:
        obs = [rows[r["i"], r["version"], arm] for r in cases]
        for x, r in zip(obs, cases, strict=True):
            if (
                x["n"] != 320
                or x["source"] != r["records"][arm]["sha256"]
                or x["before"] + x["fixed"] - x["broke"] != x["after"]
            ):
                raise ValueError("Mismatched geometry check")
        for stage in ("before", "after"):
            scores[arm + "_" + stage] = (
                100 * (w @ np.asarray([x[stage] for x in obs], float)) / (320 * w.sum(1))
            )
    records = []
    for arm in ARMS:
        records.append(
            dict(kind="repair", **gain(scores, arm + "_after", [arm + "_before"], 1, len(ARMS) + 2))
        )
        if arm.endswith("_field"):
            group = arm.split("_")[0]
            direct = [k + "_after" for k in ARMS if k.startswith(group + "_") and k != arm]
            records.append(
                dict(kind="direct", **gain(scores, arm + "_after", direct, 1, len(ARMS) + 2))
            )
    save_csv(ROOT / "wide-checks.csv", records)


if __name__ == "__main__":
    main()
