"""Top-three retrieval with a large model. Fixed prefix and active refinement on the same pool."""

import itertools
import json
import sys

import numpy as np

from src.data import CACHE, OUT
from src.flow import lazy

from .common import bootstrap, hull, write
from .evidence_study import base, gather, panel, preference, threshold, top


def inputs(split):
    p = panel(split)
    d = np.load(CACHE / f"big-{split}.npz")
    ix = d["order"]
    ok = gather(p["ok"], ix)
    assert len(d["score"]) == ok.sum() and np.array_equal(
        ix, top(base(p, {"colbert": 1}), ix.shape[1])
    )
    big = np.zeros(ix.shape, "d")
    big[ok] = d["score"]
    evidence = json.loads((OUT / "evidence.json").read_text())
    scores = {
        "colbert": base(p, {"colbert": 1}),
        "fusion": base(p, evidence["late"]),
        "small": base(p, {"ettin": 1}),
        "mixed": base(p, {"colbert": 1, "ettin": 1}),
    }
    values = {name: gather(x, ix).astype("d") for name, x in scores.items()}
    y = dict(
        truth=gather(p["truth"], ix),
        ok=ok,
        cross=big,
        size=ok.sum(1),
        group=p["group"],
        id=p["id"],
        full=p["truth"].sum(1),
    )
    return y, values


def measure(y, ids):
    good = gather(y["truth"], ids)
    count = good.sum(1)
    return dict(
        hit1=good[:, 0].astype("d"),
        hit3=(count > 0).astype("d"),
        recall=count / y["full"],
        complete=(count == y["full"]).astype("d"),
    )


def means(y, ids):
    return {k: v.mean() for k, v in measure(y, ids).items()}


def choose():
    y, values = inputs("dev")
    rows = []
    cfg = {}
    for name, b in values.items():
        direct = []
        cross = np.where(y["ok"], y["cross"], -1e6)
        for w in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3]:
            vals = means(y, top(w * b + cross))
            direct.append((preference(vals), w))
        cfg[name + "_weight"] = max(direct)[1]
        for rate, center, cap in itertools.product(
            [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0],
            [2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 20.0],
        ):
            idx, depth, _, _ = threshold(y, b, rate, center, cap)
            v = means(y, idx)
            rows.append(
                dict(
                    prior=name,
                    rate=rate,
                    center=center,
                    cap=cap,
                    reads=depth.mean(),
                    objective=preference(v),
                    **v,
                )
            )
        for lim in [4, 5, 6, 8, 12]:
            pool = [r for r in rows if r["prior"] == name and r["reads"] <= lim]
            if not pool:
                continue
            val = max(pool, key=lambda r: r["objective"])
            cfg[f"{name}_{lim}"] = {k: val[k] for k in ["prior", "rate", "center", "cap"]}
            print(
                name,
                lim,
                *(round(val[k], 4) for k in ["reads", "hit1", "hit3", "recall"]),
                flush=True,
            )
    write("big_select", rows)
    (OUT / "big.json").write_text(json.dumps(cfg, indent=2) + "\n")


def assess(split):
    y, values = inputs(split)
    cfg = json.loads((OUT / "big.json").read_text())
    table = []
    out = {}
    cost = {}
    diff = []
    fixed = {}
    trace = []
    n = len(y["ok"])
    m = y["ok"].shape[1]

    def add(tag, prior, idx, reads):
        v = measure(y, idx)
        out[tag] = v
        cost[tag] = reads.mean()
        table.append(
            dict(
                method=tag,
                prior=prior,
                n=n,
                large_passes=cost[tag],
                p95=np.quantile(reads, 0.95),
                peak=reads.max(),
                **{k: arr.mean() for k, arr in v.items()},
                count3=int(v["hit3"].sum()),
            )
        )
        if split == "novels" or tag in ["colbert_4", "colbert_6", "large_full"]:
            for i in range(n):
                trace.append(
                    dict(
                        group=y["group"][i],
                        id=y["id"][i],
                        method=tag,
                        reads=reads[i],
                        hit3=int(v["hit3"][i]),
                        hit1=int(v["hit1"][i]),
                    )
                )

    big = np.where(y["ok"], y["cross"], -1e6)
    add("large_full", "none", top(big), y["size"])
    for name, b in values.items():
        add(name, name, top(b), np.zeros(n, int))
        fixed[name] = [name, "large_full"]
        order = np.argsort(-b, axis=1, kind="stable")
        di = gather(b * cfg[name + "_weight"] + big, order)
        for k in range(3, m + 1):
            tag = f"{name}_fixed{k}"
            add(tag, name, gather(order, top(di[:, :k])), np.minimum(k, y["size"]))
            fixed[name].append(tag)
    for name, opt in cfg.items():
        if not isinstance(opt, dict):
            continue
        family = opt["prior"]
        b = values[family]
        idx, nread, order, final = threshold(y, b, opt["rate"], opt["center"], opt["cap"])
        assert np.array_equal(idx, gather(order, top(final)))
        for i in range(n):
            col = order[i, : y["size"][i]]

            def observe(j, i=i, col=col, opt=opt):
                z = y["cross"][i, col[j]]
                return max(
                    -opt["cap"], -np.logaddexp(0.0, -opt["rate"] * (z - opt["center"]))
                ), int(col[j])

            choice, count = lazy(b[i, col], observe, k=3)
            assert [a[2] for a in choice] == idx[i].tolist() and count == nread[i]
        add(name, family, idx, nread)
        controls = fixed[family]
        for metric, pred in out[name].items():
            val, i, j, w = hull(
                [cost[k] for k in controls], [out[k][metric].mean() for k in controls], nread.mean()
            )
            x, z = controls[i], controls[j]
            comp = pred - w * out[x][metric] - (1 - w) * out[z][metric]
            a, lower_ci, u = bootstrap(comp, y["group"])
            diff.append(
                dict(
                    policy=name,
                    metric=metric,
                    left=x,
                    right=z,
                    left_weight=w,
                    control_mean=val,
                    delta=a,
                    lo=lower_ci if split == "test" else "",
                    hi=u if split == "test" else "",
                )
            )
    write("large_" + split, table)
    write("large_" + split + "_paired", diff)
    write("large_" + split + "_trace", trace)
    for t in table:
        if "fixed" not in t["method"]:
            print(
                t["method"],
                round(t["large_passes"], 2),
                t["count3"],
                round(t["hit3"], 4),
                round(t["recall"], 4),
            )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "choose":
            choose()
        else:
            assess(s)
