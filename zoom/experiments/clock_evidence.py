"""Reveal marked passages only after both top-set procedures have completed."""

import numpy as np
import pandas as pd

from src.data import RESULTS

from .clock_edition import ORDER, STEPS, paths
from .common import write
from .hop_eval import Evidence
from .volume_data import full, gold

LEVELS = (1, 2, 4, 8, 16, 32, 64, 256, 1024, 4096, 65536, STEPS)
OBS = (0, 0.25, 1, 4, 16, 64, 256)
SCORES = ("complete", "fraction", "any")


def report_one(series, tag, ids, markers, need, base, terms, info):
    available = np.unique(ids)
    raw = markers[ids]
    bits = np.bitwise_or.reduce(raw, axis=1)
    count = np.bitwise_count(bits) / need
    mass = series.lengths if series is not None else np.ones(len(ids))
    avg = np.average(np.stack([count == 1, count, count > 0], axis=1), 0, weights=mass)
    data = []

    def record(label, total, quality):
        data.append(
            dict(
                **info,
                label=label,
                scale=tag,
                total=total,
                complete=quality[0],
                fraction=quality[1],
                any=quality[2],
            )
        )

    def quality(m):
        p = np.bitwise_count(np.bitwise_or.reduce(markers[m])) / need
        return float(p == 1), p, float(p > 0)

    record("oracle", 32, [float(count.max() == 1), count.max(), float(count.max() > 0)])
    record("mean", 32, avg)
    record("union", len(available), quality(available))
    record("direct_equal", len(available), quality(base[: len(available)]))
    record("bm_equal", len(available), quality(terms[: len(available)]))
    return data


def reveal():
    parts, all_runs = paths()
    with np.load(ORDER) as f:
        base = f["dense"]
        terms = f["bm"]
    row_begin, doc_begin = 0, 0
    data = []
    cases = []
    markers = np.zeros(parts[:, 1].sum(), "u1")
    for j, m, n in parts:
        x = full(j)
        y = gold(j)
        e = Evidence(x, y)
        assert e.n == n
        for u, target in enumerate(y["target"]):
            probe = row_begin + u
            markers[doc_begin : doc_begin + m] = 0
            for b, idx in enumerate(target):
                for location in y["aligned"][idx]:
                    markers[doc_begin + location] |= 1 << b
            need = len(target)
            info = dict(
                book=int(j),
                probe=probe,
                needed=need,
                primary=bool(j != 37 and e.aligned[u]),
                strict=bool(j != 37 and e.strict[u]),
            )
            run = all_runs[probe]
            for t in OBS:
                seen = run.get(int(t * STEPS / 256))
                f = np.bitwise_count(np.bitwise_or.reduce(markers[seen])) / need
                data.append(
                    dict(
                        **info,
                        label=f"heat_{t:g}",
                        scale=0,
                        total=32,
                        complete=float(f == 1),
                        fraction=f,
                        any=float(f > 0),
                    )
                )
            for key, ids in (("bm", terms[probe]), ("static", base[probe])):
                f = np.bitwise_count(np.bitwise_or.reduce(markers[ids[:32]])) / need
                data.append(
                    dict(
                        **info,
                        label=key,
                        scale=0,
                        total=32,
                        complete=float(f == 1),
                        fraction=f,
                        any=float(f > 0),
                    )
                )
            data.extend(
                report_one(
                    None,
                    "fixed",
                    run.get((np.array(OBS) * STEPS / 256).astype(int)),
                    markers,
                    need,
                    base[probe],
                    terms[probe],
                    info,
                )
            )
            for nstep in LEVELS:
                small = run.subset(STEPS // nstep)
                records = report_one(
                    small, str(nstep), small.sets, markers, need, base[probe], terms[probe], info
                )
                data.extend(records)
                cases.append(
                    dict(
                        **info,
                        intervals=nstep,
                        runs=len(small.start),
                        unique=len(np.unique(small.sets, axis=0)),
                        bytes=small.size,
                        total=len(np.unique(small.sets)),
                        minimum=small.lengths.min(),
                        entered=np.sum(
                            [
                                np.count_nonzero(~np.isin(a, b))
                                for a, b in zip(small.sets[1:], small.sets[:-1], strict=True)
                            ]
                        ),
                    )
                )
        markers[doc_begin : doc_begin + m] = 0
        row_begin += n
        doc_begin += m
    table = pd.DataFrame(data)
    shape = pd.DataFrame(cases)
    assert row_begin == len(all_runs)
    assert table.loc[table.primary, "probe"].nunique() == 1861
    a = table[table.primary].copy()
    f = a[a.label == "heat_0"]
    g = a[a.label == "static"]
    np.testing.assert_array_equal(f.fraction, g.fraction)
    logs = []
    for group, mask in (
        ("all", np.ones(len(table), bool)),
        ("primary", table.primary),
        ("strict", table.strict),
        *((f"need{k}", table.primary & (table.needed == k)) for k in range(1, 5)),
    ):
        for (method, scale), v in table[mask].groupby(["label", "scale"], sort=False):
            logs.append(
                dict(
                    panel=group,
                    method=method,
                    scale=scale,
                    n=len(v),
                    rate=v.total.mean(),
                    **{k: v[k].mean() for k in SCORES},
                    success=v.complete.sum(),
                )
            )
    write("clock_relevance", logs)
    trials = []
    for number, part in shape.groupby("intervals"):
        trials.append(
            dict(
                intervals=number,
                observations=number + 1,
                n=len(part),
                runs=part.runs.sum(),
                mean=part.runs.mean(),
                median=part.runs.median(),
                p95=part.runs.quantile(0.95),
                max=part.runs.max(),
                distinct=part.unique.sum(),
                participants=part.total.mean(),
                changes=part.entered.sum(),
                bytes=part.bytes.sum(),
                retained=(part.minimum <= 1).sum(),
                raw=len(part) * (number + 1) * 32 * 4,
            )
        )
    write("clock_distinct", trials)
    a["case"] = a.label + "|" + a.scale.astype(str)
    comparisons = [
        ("oracle|1048576", "static|0"),
        ("oracle|1048576", "oracle|fixed"),
        ("oracle|1048576", "oracle|256"),
        ("union|1048576", "direct_equal|1048576"),
        ("union|1048576", "union|fixed"),
        ("union|1048576", "bm_equal|1048576"),
        ("union|1048576", "union|256"),
        ("mean|1048576", "static|0"),
        ("static|0", "bm|0"),
    ]
    comparisons.extend((f"heat_{t:g}|0", "static|0") for t in OBS[1:])
    by = (
        a.groupby(["book", "case"])[[*SCORES, "probe"]]
        .agg(
            complete=("complete", "sum"),
            fraction=("fraction", "sum"),
            any=("any", "sum"),
            n=("probe", "count"),
        )
        .reset_index()
    )
    by.to_csv(RESULTS / "clock_relevance_books.csv", index=False)
    n = by.book.nunique()
    rnd = np.random.default_rng(4137)
    weights = np.vstack([np.ones(n), rnd.multinomial(n, np.full(n, 1 / n), size=5000)])
    diff = []
    for metric in SCORES:
        v = by.pivot(index="book", columns="case", values=metric)
        counts = by.pivot(index="book", columns="case", values="n")
        assert not v.isna().any().any()
        x = (weights @ v.to_numpy()) / (weights @ counts.to_numpy())
        for selected, ref in comparisons:
            z = x[:, v.columns.get_loc(selected)] - x[:, v.columns.get_loc(ref)]
            lo, hi = np.quantile(z[1:], [0.025, 0.975])
            diff.append(
                dict(method=selected, reference=ref, metric=metric, delta=z[0], lo=lo, hi=hi)
            )
    write("clock_relevance_diff", diff)
    show = pd.DataFrame(logs)
    print(
        show[(show.panel == "primary") & show.scale.isin([0, "fixed", "1048576"])]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    reveal()
