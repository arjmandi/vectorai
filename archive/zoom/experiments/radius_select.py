"""Select all policies and intervention arms using check only."""

import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS
from src.radius_buy import LAWS, SCORES, Policy

from .common import write
from .radius_prices import CAPS, CROPS

LOCK = OUT / "radius.json"
FIELDS = tuple(Policy.__dataclass_fields__)


def pick(data, goal):
    qualified = None
    order = ["tokens", "name"]
    if goal in ("protected", "ordinary"):
        floor = "worst" if goal == "protected" else "average"
        qualified = bool((data[floor] >= -0.01).any())
        if qualified:
            ok = data[data[floor] >= -0.01]
            data = ok[ok.cap == ok.cap.min()]
        by = (
            ["balanced", "utility"]
            if goal == "protected" or not qualified
            else ["utility", "balanced"]
        )
    elif goal == "admission":
        by = ["eligible", "match"]
    elif goal == "credit":
        by = ["oracle", "supported"]
    else:
        raise ValueError(goal)
    columns = [*by, *order]
    return data.sort_values(columns, ascending=[k in order for k in columns], kind="stable").iloc[
        0
    ], qualified


def choose():
    grid = pd.read_csv(RESULTS / "radius_screen.csv")
    if len(grid) != grid.name.nunique() or not np.isfinite(grid.worst).all():
        raise ValueError("Check screen")
    raw = {}
    logs = []

    def select(label, df, goal):
        best, ok = pick(df, goal)
        assert label not in raw
        fields = {k: best[k] for k in FIELDS}
        spec = Policy(**{**fields, "premium": int(best.premium), "cap": int(best.cap)})
        assert best["name"] == spec.name
        raw[label] = spec
        logs.append(dict(role=label, goal=goal, qualified=ok, count=len(df), **best.to_dict()))

    main = grid[grid["mode"] == "core"]
    full = grid[grid["mode"] == "full"]
    flat = grid[(grid.cap == 160) & (grid.premium == 0)]
    for mode in ("core", "full"):
        a = flat[flat["mode"] == mode]
        for law in LAWS:
            b = a[a.law == law]
            for goal, rank in (("admission", "copy"), ("credit", "deliver")):
                select(f"{law}_{mode}_{goal}", b[b.score == rank], goal)
    by_width = flat[
        (flat.law == "admit") & (flat.score == "copy") & flat["mode"].isin([*CROPS, "full"])
    ]
    select("fixed_admission", by_width, "admission")
    for mode in CROPS:
        select(mode + "_admission", by_width[by_width["mode"] == mode], "admission")
    for p, df in (("buy", main), ("full", full)):
        for goal in ("protected", "ordinary"):
            select(f"{p}_{goal}", df, goal)
            for k in LAWS:
                select(f"{p}_{k}_{goal}", df[df.law == k], goal)
            for cap in CAPS:
                select(f"{p}_{goal}_{cap}", df[df.cap == cap], goal)
    for k in (
        "admit_core_admission",
        "credit_core_credit",
        "buy_admit_protected",
        "buy_protected",
        "buy_ordinary",
        "buy_protected_160",
        "buy_protected_128",
    ):
        z = raw[k]
        for mode in ("round", "once", "direct", "full", *CROPS):
            raw[k + "_use_" + mode] = replace(z, mode=mode)
        for label in LAWS:
            raw[k + "_law_" + label] = replace(z, law=label)
        for score in SCORES:
            raw[k + "_score_" + score] = replace(z, score=score)
        raw[k + "_neutral"] = replace(z, premium=0)
    plans = {v.name: asdict(v) for v in raw.values()}
    mapping = {k: v.name for k, v in raw.items()}
    LOCK.write_text(json.dumps(dict(plans=plans, roles=mapping), sort_keys=True, indent=2) + "\n")
    write("radius_selection", logs)
    for r in logs:
        if r["role"] in (
            "admit_core_admission",
            "fixed_admission",
            "credit_core_credit",
            "buy_protected",
            "full_protected",
            "buy_ordinary",
        ):
            print(
                r["role"],
                r["name"],
                r["qualified"],
                *[
                    round(r[k], 4)
                    for k in ("eligible", "match", "f1", "hit", "hard", "late", "worst")
                ],
            )
    print("roles", len(raw), "policies", len(plans))


def selected():
    raw = json.loads(LOCK.read_bytes())
    plans = {k: Policy(**v) for k, v in raw["plans"].items()}
    assert set(raw["roles"].values()) == set(plans) and all(k == v.name for k, v in plans.items())
    return raw["roles"], plans


if __name__ == "__main__":
    choose()
