"""Price all book-dependent objects, verify ordered outputs and report source differences."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.source_query import selected

from .adapter_times import COST, FIELDS, compare, price, setup
from .common import write
from .lexicon_fit import HOME
from .lexicon_live import MATCH, PRIMARY, SUITE, local, stage
from .library_report import Evaluation, extract


def profile(key, step, filtered, dynamic, fixed, on_disk):
    solve = packing = filters = 0.0
    size = load = 0
    if step:
        b = dynamic[(dynamic.model == key) & dynamic.step.isin(step)]
        if len(b) != len(step) * dynamic.book.nunique():
            raise ValueError("Missing selected book maps")
        paid = b[b.step == max(step)]
        solve = float(paid.incidence.sum() + paid.solve.sum())
        packing = float(b.packing.sum() + b.writing.sum())
        size = int(b.bytes.sum())
        a = on_disk[(on_disk.model == key) & (on_disk.kind == "table") & on_disk.step.isin(step)]
        assert len(a) == len(b) and a.bytes.sum() == size
        load = a.seconds.sum()
    if filtered:
        f = fixed[fixed.model == key]
        a = on_disk[(on_disk.model == key) & (on_disk.kind == "filter")]
        assert len(a) == len(f) == dynamic.book.nunique() and a.bytes.sum() == f.bytes.sum()
        size += int(f.bytes.sum())
        filters = float(f.seconds.sum())
        load += a.seconds.sum()
    return dict(solve=solve, packing=packing, filters=filters, table_read=load, tables=size)


def charge(tag, info, ledger, dynamic, fixed, loads):
    if tag in MATCH:
        base, size, extra = price(info, ledger, tag)
        b = profile("sse", (), False, dynamic, fixed, loads)
        return dict(prep=base, indexed=size, extra=extra, base=base, newmodel=0.0, **b)
    role = local(tag.rsplit("_", 1)[0])
    key, steps = selected(role)
    base, size = setup(info, ledger, "count" if key == "bge" else "cheap")
    base += info.native - (info.bge if key == "bge" else 0)
    b = profile(key, steps, role.endswith("_heat") or role == "diffuse", dynamic, fixed, loads)
    m = loads[(loads.kind == "reader") & (loads.model == role)].iloc[0]
    cost = sum(b[k] for k in ("solve", "packing", "filters", "table_read"))
    return dict(
        prep=base + cost + m.seconds,
        indexed=size + b["tables"],
        extra=m.bytes,
        base=base,
        newmodel=m.seconds,
        **b,
    )


def checks(x, ref, words, mode, baseline):
    y = extract(x[32], words)
    z = extract(ref[32], words)
    count = 0
    changed = np.zeros(len(x[32]), bool)
    for k in y:
        for i in range(y[k].shape[1]):
            alt = np.array(
                [
                    not np.array_equal(a[c], b[d])
                    for a, c, b, d in zip(x[32], y[k][:, i], ref[32], z[k][:, i], strict=True)
                ]
            )
            count += int(alt.sum())
            changed |= alt
    return dict(
        method=mode,
        base=baseline,
        n=len(changed),
        top8=(x[8] != ref[8]).any(1).sum(),
        top32=(x[32] != ref[32]).any(1).sum(),
        sets8=(np.sort(x[8], axis=1) != np.sort(ref[8], axis=1)).any(1).sum(),
        sets32=(np.sort(x[32], axis=1) != np.sort(ref[32], axis=1)).any(1).sum(),
        outputs=count,
        questions=changed.sum(),
    )


def inspect(phase):
    name = "lexicon_live_" + phase
    part = stage(phase)
    data = pd.read_csv(RESULTS / (name + "_blocks.csv"))
    assert not data.duplicated(["offset", "method"]).any()
    assert set(data.method) == set(SUITE)
    assert (data.groupby("offset").method.nunique() == len(SUITE)).all()
    m = pd.read_csv(RESULTS / f"library_fit_books_{part}.csv").sum(numeric_only=True)
    s = pd.read_csv(RESULTS / (name + "_setup.csv")).iloc[0]
    loads = pd.read_csv(RESULTS / (name + "_loads.csv"))
    dynamic = pd.read_csv(RESULTS / f"lexicon_bank_{part}.csv")
    fixed = pd.read_csv(RESULTS / f"lexicon_filter_{part}.csv")
    e = Evaluation(part)
    n = data[data.method == PRIMARY].n.sum()
    assert phase != "test" or n == len(e.book.need)
    keep = e.book.groups["primary"][:n]
    rows = []
    parity = []
    with (
        np.load(RESULTS / (name + "_predictions.npz")) as f,
        np.load(HOME / f"answers-{part}.npz") as cache,
        np.load(RESULTS / ("adapter_live_" + phase + "_predictions.npz")) as old,
    ):
        for tag in SUITE:
            v = {k: f[tag + "_" + str(k)] for k in (8, 32)}
            if tag in MATCH:
                ref = {k: old[tag + "_" + str(k)] for k in v}
                label = "adapter_" + tag
            else:
                role = local(tag.rsplit("_", 1)[0])
                ref = {k: cache[role][:n, :k] for k in v}
                label = "stored_" + role
            check = checks(v, ref, e.book.words, tag, label)
            parity.append(check)
            if tag.endswith("_same") or tag in MATCH:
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
            b = charge(tag, s, m, dynamic, fixed, loads)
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
        e.finish(
            name, PRIMARY, extra=("raw_copy_fast", "static_fast", "count_original", "dual_fast")
        )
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
