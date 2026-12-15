"""Evaluate invoice, independent address checks and the stronger contextual screen."""

import json
import sys

import numpy as np
import pandas as pd

from src.clue_reader import SUITES, local
from src.coincident_reader import BAND, CONTEXT
from src.data import RESULTS

from .adapter_times import COST, FIELDS, compare, setup
from .clue_data import HOME
from .clue_live import OLD, stage, suite
from .clue_scores import POLICY
from .coincidence_times import charge
from .common import write
from .lexicon_times import checks
from .library_report import Evaluation


def receipt(tag, info, ledger, write_cost, filters, loads, book):
    if tag in OLD:
        return dict(
            **charge(tag, info, ledger, write_cost, filters, loads),
            table=0.0,
            cells=0.0,
            shared_table=0,
        )
    family, role, _, _ = tag.split("_")
    key, width = SUITES[family]
    base, size = setup(info, ledger, "count" if key in CONTEXT else "cheap")

    def paid(k):
        return loads.loc[loads.kind == k, "seconds"].sum()

    base += paid("base")
    positions = spectral = atoms = 0.0
    added = write_cost.semantic_bytes
    if role != "global":
        positions = write_cost.words + write_cost.save_words + write_cost.read_words + paid("word")
        added += write_cost.word_bytes
    expansion = (
        write_cost.semantic
        + write_cost.save_semantic
        + write_cost.read_semantic
        + paid("expansion")
        + paid("semantic")
    )
    if key in BAND:
        spectral = filters.seconds + paid("filter")
        added += filters.bytes
    reader = loads[(loads.kind == "alternative") & (loads.model == family + "_" + role)].iloc[0]
    table = book.loc[str(width)]
    look = (
        paid("table") + paid("projection" + str(width)) + table.build + table.save + table.tokenize
    )
    added += table.bytes
    if local(role):
        v = book.loc["local"]
        atoms = v.build + v.save + paid("atoms")
        added += v.bytes
    return dict(
        prep=base + positions + expansion + spectral + reader.seconds + look + atoms,
        indexed=size + int(added),
        extra=reader.bytes,
        base=base,
        newmodel=reader.seconds,
        positions=positions,
        expansion=expansion,
        spectral=spectral,
        added_bytes=int(added),
        table=look,
        cells=atoms,
        shared_table=int(loads.loc[loads.kind == "table", "bytes"].sum()),
    )


def inspect(phase):
    name = "clue_live_" + phase
    part = stage(phase)
    config = json.loads(POLICY.read_bytes())
    suite_names = suite(config)
    main = config["static"]["full"] + "_fast"
    data = pd.read_csv(RESULTS / (name + "_blocks.csv"))
    assert not data.duplicated(["offset", "method"]).any()
    assert set(data.method) == set(suite_names)
    assert (data.groupby("offset").method.nunique() == len(suite_names)).all()
    m = pd.read_csv(RESULTS / f"library_fit_books_{part}.csv").sum(numeric_only=True)
    s = pd.read_csv(RESULTS / (name + "_setup.csv")).iloc[0]
    loads = pd.read_csv(RESULTS / (name + "_loads.csv"))
    bank = pd.read_csv(RESULTS / f"coincidence_build_{part}.csv").sum(numeric_only=True)
    filt = pd.read_csv(RESULTS / f"lexicon_filter_{part}.csv")
    filt = filt[filt.model == "sse"].sum(numeric_only=True)
    book = pd.read_csv(RESULTS / f"clue_build_{part}.csv").groupby("name").sum(numeric_only=True)
    e = Evaluation(part)
    n = data[data.method == main].n.sum()
    assert phase != "test" or n == len(e.book.need)
    keep = e.book.groups["primary"][:n]
    rows = []
    parity = []
    with (
        np.load(RESULTS / (name + "_predictions.npz")) as f,
        np.load(HOME / f"answers-{part}.npz") as cache,
        np.load(RESULTS / ("coincidence_live_" + phase + "_predictions.npz")) as old,
    ):
        for tag in suite_names:
            v = {k: f[tag + "_" + str(k)] for k in (8, 32)}
            if tag in OLD:
                ref = {k: old[tag + "_" + str(k)] for k in v}
                label = "live_" + tag
            else:
                role = tag.rsplit("_", 1)[0]
                ref = {k: cache[role][:n, :k] for k in v}
                label = "stored_" + role
            check = checks(v, ref, e.book.words, tag, label)
            parity.append(check)
            if tag.endswith("_same") or tag in OLD:
                assert check["top8"] == 0 and check["top32"] == 0, check
            if phase == "test":
                e.evaluate(tag, v)
            row = data[data.method == tag]
            assert n == len(v[8]) == row.n.sum()
            d = row[[*COST, "raw", "prefix", "tokens", "atoms"]].sum().to_dict()
            for k in (8, 32):
                assert np.all(v[k] >= 0) and np.all(v[k] < len(e.book.words))
                ids = np.tile(np.arange(k, dtype="i"), (len(e.book.need), 1))
                ids[:n] = v[k]
                y = e.book.share(ids)[:n][keep]
                d[f"complete{k}"] = np.mean(y == 1.0)
                d[f"coverage{k}"] = np.mean(y)
            b = receipt(tag, s, m, bank, filt, loads, book)
            rows.append(
                dict(
                    method=tag,
                    n=n,
                    eligible=keep.sum(),
                    ms=1000 * d["total"] / n,
                    p95=1000 * np.quantile(row.total / row.n, 0.95),
                    initial=b["prep"] + d["total"],
                    **d,
                    **b,
                )
            )
    if phase == "test":
        e.finish(name, main)
        primary = config["static_joint"]["full"] + "_fast"
        if primary != main:
            e.finish(name + "_joint", primary)
    write(name + "_check", parity)
    df = pd.DataFrame(rows)

    def gap(t):
        return (t - df[list(FIELDS)]).max(axis=1).clip(lower=0.0)

    for k, ref in (
        ("loss", "count_original"),
        ("other", "dual_original"),
        ("strong", "together_direct_512_fast"),
    ):
        df[k] = gap(df[df.method == ref][list(FIELDS)].iloc[0])
    earlier = pd.read_csv(RESULTS / ("coincidence_live_" + phase + ".csv"))
    df["all_earlier"] = gap(earlier[list(FIELDS)].max())
    df["envelope"] = gap(df[list(FIELDS)].max())
    df["allowed"] = df.strong <= 0.01 + 1e-12
    write(name, df.to_dict("records"))
    compare(name, data, df)
    print(
        df.sort_values("total")[
            [
                "method",
                "total",
                "queries",
                "search",
                "prep",
                "complete8",
                "complete32",
                "strong",
                "allowed",
            ]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("smoke", "pilot", "test")
        inspect(job)
