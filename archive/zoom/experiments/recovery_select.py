"""Declare independently optimized controls and matched modifications on check."""

import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS
from src.recovery import TARGETS, Recipe

from .common import write
from .recovery_prices import AIMS, CAPS, KEYS

LOCK = OUT / "recovery.json"
LAWS = ("need", "path")
FOCAL = (
    "need_core",
    "path_core",
    "need_once",
    "need_direct",
    "need_round",
    "need_bare",
    "without_core",
    "gap_core",
    "repair_core",
    "source_core",
    "alternative",
    "everything",
)


def settings(record):
    r = dict((k, record[k]) for k in KEYS)
    return Recipe(**{**r, "cap": int(r["cap"]), "premium": int(r["premium"])})


def family(a, key):
    if key == "everything":
        return a
    if key == "alternative":
        return a[~(a.task.isin(LAWS) & (a.solver == "core"))]
    role, solver = key.split("_")
    return a[(a.task == role) & (a.solver == solver)]


def select(df, criterion):
    floor = criterion in ("protected", "ordinary")
    col = "worst" if criterion == "protected" else "average"
    objective = (
        "balanced"
        if criterion == "protected"
        else "utility"
        if criterion == "ordinary"
        else criterion
    )
    admit = df[col] >= -0.01
    ok = bool(admit.any()) if floor else None
    if floor:
        if ok:
            a = df.loc[admit]
            df = a[a.cap == a.cap.min()]
        else:
            objective = "balanced"
    by = list(dict.fromkeys([objective, "match", "tokens", "name"]))
    return df.sort_values(by, ascending=[k in ("tokens", "name") for k in by], kind="stable").iloc[
        0
    ], ok


def choose():
    grid = pd.read_csv(RESULTS / "recovery_report.csv")
    if len(grid) != grid.name.nunique() or not np.isfinite(grid.worst).all():
        raise ValueError("Invalid set of unique forecasts")
    roster = {}
    rows = []
    for key in FOCAL:
        sub = family(grid, key)
        assert set(sub.cap) == set(CAPS)
        for limit in [None, *CAPS]:
            a = sub if limit is None else sub[sub.cap == limit]
            for obj in (*AIMS, "protected", "ordinary"):
                r, ok = select(a, obj)
                cfg = settings(r)
                if cfg.name != r["name"]:
                    raise ValueError("Modified recipe")
                title = f"{key}_{obj}" + ("" if limit is None else "_" + str(limit))
                roster[title] = cfg
                rows.append(
                    dict(
                        role=title,
                        group=key,
                        restriction=limit,
                        goal=obj,
                        qualified=ok,
                        **r.to_dict(),
                    )
                )
    for task in LAWS:
        for obj in ("protected", "ordinary", "protected_128", "protected_160", "protected_224"):
            key = task + "_core_" + obj
            cfg = roster[key]
            for method in ("once", "direct", "round", "bare"):
                roster[key + "_use_" + method] = replace(cfg, solver=method)
            for forecast in (*TARGETS, "gap"):
                if forecast != cfg.task:
                    roster[key + "_use_" + forecast] = replace(cfg, task=forecast)
            roster[key + "_unweighted"] = replace(cfg, premium=0)
            roster[key + "_original"] = replace(cfg, z=1.5, u=0.0, adjust=0.0)
    plans = {k.name: asdict(k) for k in roster.values()}
    mapping = {k: v.name for k, v in roster.items()}
    LOCK.write_text(json.dumps(dict(names=mapping, plans=plans), sort_keys=True, indent=2) + "\n")
    write("recovery_selection", rows)
    print(len(mapping), "roles from", len(plans), "configurations")
    for item in rows:
        if item["restriction"] is None and item["goal"] == "protected":
            print(item["role"], item["qualified"], item["name"], round(item["worst"], 4))


def selected():
    x = json.loads(LOCK.read_bytes())
    cfg = {k: Recipe(**v) for k, v in x["plans"].items()}
    assert set(x["names"].values()) == set(cfg) and all(k.name == n for n, k in cfg.items())
    return x["names"], cfg


if __name__ == "__main__":
    choose()
