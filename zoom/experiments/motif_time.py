"""Same frozen one-step choice with either one step or twenty, paired by question."""

import time

import numpy as np
from catboost import CatBoostClassifier

from src.motif_walk import Network

from .common import write
from .motif_data import location
from .motif_rank import observe, scores, trained
from .motif_read import apply
from .volume_data import full, titles


def run(j, model, rng):
    v = observe(j)
    p, w, m, df, f, _ = v
    source = full(j)
    network = Network(source["docs"])
    with np.load(location(j)) as a:
        ids = a["ids"]
        term = a["keep"]
        valid = a["present"]
    stats = []
    x = np.zeros((*p.shape, 6, 3, 4), "f")
    for i, question in enumerate(source["questions"]):
        args = (ids[i], p[i], m[i].astype(bool), term[i], f["common"][i], valid[i], question)
        key = np.argsort(-f["common"][i], kind="stable")
        start = time.perf_counter_ns()
        for h in key[valid[i, key]][:4]:
            network.theme(int(term[i, h]))
        init = time.perf_counter_ns() - start
        traces = {}
        bill = {}
        short_first = bool(rng.integers(2))
        for k in [1, 20] if short_first else [20, 1]:
            start = time.perf_counter_ns()
            values, n = network.walk(*args, steps=k)
            traces[k] = values[:, :2].copy()
            bill[k] = time.perf_counter_ns() - start
        np.testing.assert_array_equal(traces[1], traces[20])
        x[i, :, 0] = traces[1][:, 1].transpose(1, 0, 2)
        x[i, :, 5] = traces[1][:, 0].transpose(1, 0, 2)
        stats.append(
            dict(
                book=j,
                question=i,
                first=short_first,
                preparation=init,
                brief=bill[1],
                full=bill[20],
                edges=n,
            )
        )
    y, _, _ = apply(model, (p, w, m, df, f, x))
    with np.load(scores(j)) as a:
        np.testing.assert_array_equal(y, a["first_large"])
    return stats


def main():
    rng = np.random.default_rng(35864)
    model = CatBoostClassifier().load_model(str(trained("first", "large")))
    records = []
    run(16, model, rng)
    for j in titles("test"):
        data = run(j, model, rng)
        print(j, round(sum(r["full"] for r in data) * 1.0e-9, 3), flush=True)
        records.extend(data)
    write("motif_pairs_test", records)
    groups = sorted({35 if j == 37 else j for j in titles("test")})
    draws = rng.integers(len(groups), size=(8192, len(groups)))
    out = []
    for include in (False, True):
        table = np.array(
            [
                [
                    sum(
                        (r[key] + include * r["preparation"]) * 1.0e-9
                        for r in records
                        if (35 if r["book"] == 37 else r["book"]) == j
                    )
                    for j in groups
                ]
                for key in ("brief", "full")
            ]
        )
        a, b = table.sum(1)
        u, v = table[:, draws].sum(2)
        lo, hi = np.quantile(v / u, [0.025, 0.975])
        out.append(
            dict(
                setup=include,
                n=len(records),
                groups=len(groups),
                brief=a,
                full=b,
                speed=b / a,
                lo=lo,
                hi=hi,
            )
        )
    write("motif_time", out)
    print(out)


if __name__ == "__main__":
    main()
