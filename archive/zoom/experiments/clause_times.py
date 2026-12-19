"""Per-document speedups and first-use prices for the fixed 17-topic menu."""

import sys

import numpy as np
import pandas as pd

from experiments.clause_inference import write
from src.clause_data import CACHE, RESULTS
from src.clause_serve import MILESTONES


def pair(phase):
    records = pd.read_csv(RESULTS / f"clause_service_{phase}.csv")
    if phase == "test":
        assert records.doc.nunique() == 12 and records.trial.nunique() == 2
    assert (records.groupby(["model", "doc", "trial"]).topic.agg(tuple) == MILESTONES).all()
    assert np.allclose(
        records.increment.groupby([records.model, records.doc, records.trial]).cumsum(),
        records.elapsed,
    )
    means = records.groupby(["model", "doc", "topic"]).mean(numeric_only=True).reset_index()
    out = []
    diffs = []
    n = means.doc.nunique()
    index = np.random.default_rng(187).multinomial(n, np.ones(n) / n, size=5000)
    for k in MILESTONES:
        x = means[means.topic == k].sort_values("doc")
        times = x.pivot(index="doc", columns="model", values="elapsed")
        assert times.notna().all().all()
        for name in times:
            y = x[x.model == name]
            avg = times[name].mean()
            dist = times[name].to_numpy()
            rec = dict(
                model=name,
                k=k,
                docs=n,
                reps=records.trial.nunique(),
                mean=avg,
                p50=np.median(dist),
                p95=np.quantile(dist, 0.95),
            )
            costs = (
                "setup_s",
                "encode_s",
                "infer_s",
                "calibrate_s",
                "show_s",
                "emit_s",
                "increment",
                "bytes",
                "words",
                "windows",
                "tokens",
                "padded",
                "layer_tokens",
                "padded_layer",
                "start_width",
                "end_width",
                "batches",
            )
            rec.update({f: y[f].mean() for f in costs})
            rec["cache_peak"] = y.cache_peak.max()
            out.append(rec)
            for other in times:
                if other == name:
                    continue
                z = times[other].to_numpy()
                ratio = (index @ z) / (index @ dist)
                hi, lo = np.quantile(ratio, [0.975, 0.025])
                diffs.append(
                    dict(
                        model=name,
                        base=other,
                        k=k,
                        docs=n,
                        speed=z.mean() / avg,
                        lo=lo,
                        hi=hi,
                        faster=np.count_nonzero(z > dist),
                        saving=z.mean() - avg,
                    )
                )
    write(f"clause_service_{phase}_average", out)
    write(f"clause_service_{phase}_diff", diffs)
    print(phase, n, "documents", len(out), "costs", len(diffs), "differences", flush=True)


def complete():
    deploy = pd.read_csv(RESULTS / "clause_service_throughput.csv")
    work = pd.read_csv(RESULTS / "clause_public_test.csv").iloc[0]
    n = int(work.pairs / 17)
    assert (deploy.documents == n).all()
    raw = np.load(CACHE / "external-test.npz")["lengths"]
    out = []
    for k in MILESTONES:
        selected = raw[raw[:, 1] < k]
        tokens = int(selected[:, 2].sum())
        padding = len(selected) * 512
        for row in deploy.itertuples():
            out.append(
                dict(
                    model=row.model,
                    k=k,
                    docs=n,
                    windows=len(selected),
                    public_tokens=tokens,
                    public_padded=padding,
                    shared_tokens=row.tokens,
                    shared_padded=row.padded,
                    layers=row.layer_tokens,
                    padded_layers=row.padded_layer,
                    ratio=tokens / row.tokens if row.tokens else np.nan,
                    layer_ratio=tokens * 12 / row.layer_tokens if row.layer_tokens else np.nan,
                    padded_ratio=padding * 12 / row.padded_layer if row.padded_layer else np.nan,
                )
            )
        if k == 17:
            assert (
                len(selected) == work.windows and tokens == work.tokens and padding == work.padded
            )
    write("clause_service_tokens", out)


if __name__ == "__main__":
    pair(sys.argv[1])
    if sys.argv[1] == "test":
        complete()
