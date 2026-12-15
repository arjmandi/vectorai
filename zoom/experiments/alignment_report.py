"""Paired confidence summaries for independent articles after all choices are frozen."""

import argparse

import numpy as np
import pandas as pd

from src.data import RESULTS

from .alignment_data import MAIN, TRANSFER, parts
from .common import write


def contrast(methods):
    pairs = {}
    for candidate, bases in [
        (
            "selected",
            [
                "direct",
                "cal_standard",
                "cal_direct",
                "cal_early",
                "cal_broken",
                "cal_fixed",
                "cal_change",
                "cal_location",
                "main_field",
                "main_direct",
                "maps",
                "state",
                "whole_centered",
                "old_local",
                "old_local_free",
                "old_strict",
                "old_free",
                "old_no_flow",
                "edit_selected",
                "edit_direct",
                "edit_same_free",
                "word_strict",
                "word_same_free",
                "oracle",
                "oracle_free",
                "selected_free",
                "main_direct_free",
                "main_field_free",
            ],
        ),
        (
            "direct",
            [
                "cal_direct",
                "main_direct",
                "edit_selected",
                "old_local",
                "direct_free",
                "cal_broken",
            ],
        ),
        ("main_field", ["main_direct", "state", "edit_selected", "old_local", "main_field_free"]),
        ("maps", ["state", "scalar", "stationary", "disrupted", "cut"]),
        (
            "area_32",
            [
                "area_1",
                "area_2",
                "area_4",
                "area_8",
                "area_16",
                "prior_32",
                "area_fix_estimated",
                "area_fix_unit",
                "area_fix_length",
                "scalar_euclidean",
                "area_permuted",
                "area_reversed",
                "change_32",
            ],
        ),
        (
            "change_32",
            [
                "change_1",
                "change_8",
                "prior_32",
                "change_fix_estimated",
                "change_reversed",
                "change_permuted",
            ],
        ),
        ("oracle_free", ["oracle", "selected_free"]),
    ]:
        for b in bases:
            if b in methods and candidate in methods:
                pairs[candidate, b] = None
    return list(pairs)


def stat(data, partition, small=False):
    # All requests have one row per method. Share all resampling weights.
    keys = ["part", "index"] if "index" in data else ["part", "id"]
    metrics = ["macro", "short", "medium", "long"]
    if not small:
        metrics += ["r1", "r2"]
    a = data.pivot(index=keys, columns="method", values=metrics)
    if a.isna().any().any():
        raise ValueError("Method without output")
    methods = sorted(data.method.unique())
    n = len(a)
    out = data.drop(columns=[x for x in ["index", "part", "source", "id"] if x in data])
    summary = out.groupby("method", as_index=False).mean(numeric_only=True)
    summary["n"] = n
    summary["partition"] = partition
    pairs = contrast(methods)
    m = np.stack([a[s, x].values - a[s, y].values for x, y in pairs for s in metrics], axis=1)
    rng = np.random.default_rng(53541)
    draws = rng.multinomial(n, np.full(n, 1 / n), 5000).astype("f")
    q = np.quantile(draws @ m / n, [0.025, 0.975], axis=0)
    detail = []
    for j, (x, y) in enumerate(pairs):
        for k, s in enumerate(metrics):
            i = j * len(metrics) + k
            effect = m[:, i]
            detail.append(
                dict(
                    partition=partition,
                    n=n,
                    method=x,
                    base=y,
                    metric=s,
                    score=a[s, x].mean(),
                    other=a[s, y].mean(),
                    difference=effect.mean(),
                    low=q[0, i],
                    high=q[1, i],
                    positive=int((effect > 1.0e-12).sum()),
                    tie=int((abs(effect) <= 1.0e-12).sum()),
                    removed_low=(effect.sum() - effect.max()) / (n - 1),
                    removed_high=(effect.sum() - effect.min()) / (n - 1),
                )
            )
    return summary.to_dict("records"), detail


def tables(z, partition):
    output = []
    for key in [-1, 0, 1, 2]:
        block = z if key == -1 else z[z.level == key]
        for k, a in block.groupby("k"):
            if not np.all(np.isfinite(a.select_dtypes("number"))):
                raise ValueError("Nonfinite grid test")
            pieces = a.drop(
                columns=[
                    "k",
                    "level",
                    "views",
                    "matches",
                    "index",
                    "part",
                    "source",
                    "id",
                    "worst_gap",
                ]
            )
            output.append(
                dict(
                    partition=partition,
                    level=key,
                    k=k,
                    papers=a.id.nunique(),
                    views=a.views.sum(),
                    exact=a.matches.sum(),
                    share=a.matches.sum() / a.views.sum(),
                    worst_gap=a.worst_gap.max(),
                    **pieces.mean().to_dict(),
                )
            )
    return output


def report(mode):
    trial = mode == "pilot"
    cosine = mode == "cosine"
    prefix = "ladder_cosine_" if cosine else "alignment_"
    partitions = (
        {"pilot": ["pilot"]}
        if trial
        else {
            "main": MAIN,
            "transfer": [TRANSFER],
            "additional": [s for s in parts() if s not in MAIN + [TRANSFER]],
        }
    )
    totals, diffs, grid, clocks = [], [], [], []
    for name, chunks in partitions.items():

        def read(suffix="", chosen=chunks):
            return pd.concat(
                [
                    pd.read_csv(
                        RESULTS / (prefix + s.removeprefix("ladder_") + suffix + ".csv"),
                        dtype={"id": str},
                    )
                    for s in chosen
                ],
                ignore_index=True,
            )

        a = read()
        s, d = stat(a, name, cosine)
        totals.extend(s)
        diffs.extend(d)
        if not cosine:
            grid.extend(tables(read("_grid"), name))
            calls = read("_cases")
            if len(calls) != s[0]["n"] or len(calls) != calls.id.nunique():
                raise ValueError("Duplicate manuscript")
            clocks.append(
                dict(
                    partition=name,
                    n=len(calls),
                    **calls.drop(columns=["index"]).mean(numeric_only=True).to_dict(),
                )
            )
        print(name, len(s), len(d), s[0]["n"], flush=True)
    name = "alignment_" + mode + "_summary"
    write(name, totals)
    write(name + "_diff", diffs)
    if grid:
        write(name + "_grid", grid)
        write(name + "_cases", clocks)


def independent():
    import torch

    from .article_cosine import Independent
    from .ladder_cosine import measure

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = Independent()
    for part in parts():
        measure(model, part)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["pilot", "test", "cosine", "encode"])
    a = p.parse_args().task
    if a == "encode":
        independent()
    else:
        report(a)
