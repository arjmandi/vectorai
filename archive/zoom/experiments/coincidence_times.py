"""Price the word-position study and audit its 1,953 fresh queries."""

import json
import sys

import numpy as np
import pandas as pd

from src.coincident_reader import BAND, CONTEXT, GLOSS
from src.data import RESULTS

from .adapter_times import COST, FIELDS, compare, price, setup
from .coincidence_live import MATCH, PRIOR, stage, suite
from .coincidence_scores import HOME, PLAN, parts
from .common import write
from .lexicon_times import checks
from .library_report import Evaluation


def charge(tag, info, ledger, write_cost, filters, loads):
    if tag in MATCH:
        base, size, extra = price(info, ledger, tag)
        return dict(
            prep=base,
            indexed=size,
            extra=extra,
            base=base,
            newmodel=0.0,
            positions=0.0,
            expansion=0.0,
            spectral=0.0,
            added_bytes=0,
        )
    label = tag.rsplit("_", 1)[0]
    if tag == PRIOR:
        model = "diffuse"
        key, method = "band", "direct"
    else:
        key, method, _ = parts(label)
        model = key + "_" + method
    base, size = setup(info, ledger, "count" if key in CONTEXT else "cheap")

    def paid(k):
        return loads.loc[loads.kind == k, "seconds"].sum()

    base += paid("base")
    positions = expansion = spectral = bytes_ = 0.0
    if method != "direct":
        positions = write_cost.words + write_cost.save_words + write_cost.read_words + paid("word")
        bytes_ += write_cost.word_bytes
    if key in GLOSS:
        expansion = (
            write_cost.semantic
            + write_cost.save_semantic
            + write_cost.read_semantic
            + paid("expansion")
            + paid("semantic")
        )
        bytes_ += write_cost.semantic_bytes
    if key in BAND:
        spectral = filters.seconds + paid("filter")
        bytes_ += filters.bytes
    reader = loads[(loads.kind == "reader") & (loads.model == model)].iloc[0]
    return dict(
        prep=base + reader.seconds + positions + expansion + spectral,
        indexed=size + int(bytes_),
        extra=reader.bytes,
        base=base,
        newmodel=reader.seconds,
        positions=positions,
        expansion=expansion,
        spectral=spectral,
        added_bytes=int(bytes_),
    )


def inspect(phase):
    name = "coincidence_live_" + phase
    part = stage(phase)
    config = json.loads(PLAN.read_bytes())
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
    e = Evaluation(part)
    n = data[data.method == main].n.sum()
    assert phase != "test" or n == len(e.book.need)
    keep = e.book.groups["primary"][:n]
    rows = []
    parity = []
    with (
        np.load(RESULTS / (name + "_predictions.npz")) as f,
        np.load(HOME / f"answers-{part}.npz") as cache,
        np.load(RESULTS / ("lexicon_live_" + phase + "_predictions.npz")) as old,
    ):
        for tag in suite_names:
            v = {k: f[tag + "_" + str(k)] for k in (8, 32)}
            if tag in MATCH or tag == PRIOR:
                ref = {k: old[tag + "_" + str(k)] for k in v}
                label = "live_" + tag
            else:
                role = tag.rsplit("_", 1)[0]
                ref = {k: cache[role][:n, :k] for k in v}
                label = "stored_" + role
            check = checks(v, ref, e.book.words, tag, label)
            parity.append(check)
            if tag.endswith("_same") or tag in MATCH or tag == PRIOR:
                assert check["top8"] == 0 and check["top32"] == 0, check
            if phase == "test":
                e.evaluate(tag, v)
            row = data[data.method == tag]
            assert n == len(v[8]) == row.n.sum()
            d = row[[*COST, "raw", "prefix", "tokens"]].sum().to_dict()
            for k in (8, 32):
                assert np.all(v[k] >= 0) and np.all(v[k] < len(e.book.words))
                ids = np.tile(np.arange(k, dtype="i"), (len(e.book.need), 1))
                ids[:n] = v[k]
                y = e.book.share(ids)[:n][keep]
                d[f"complete{k}"] = np.mean(y == 1.0)
                d[f"coverage{k}"] = np.mean(y)
            b = charge(tag, s, m, bank, filt, loads)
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
        extra = tuple(
            k
            for k in [
                config[x]["full"] + "_fast"
                for x in ("static_control", "static_interval", "context")
            ]
            if k != main
        )
        e.finish(name, main, extra=extra)
    write(name + "_check", parity)
    df = pd.DataFrame(rows)
    for k, ref in (("loss", "count_original"), ("other", "dual_original")):
        t = df[df.method == ref][list(FIELDS)].iloc[0]
        df[k] = (t - df[list(FIELDS)]).max(axis=1).clip(lower=0.0)
    df["allowed"] = df[["loss", "other"]].max(axis=1) <= 0.01 + 1e-12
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
                "loss",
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
