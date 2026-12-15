"""Known-document transfer and progressive verification on located textual evidence."""

import itertools
import json
import sys

import numpy as np

from src.data import OUT

from .common import bootstrap, hull, write
from .evidence_cache import column, group_indices
from .evidence_data import papers


def normalized(x):
    return (x - x.mean(1, keepdims=True)) / np.maximum(1e-5, x.std(1, keepdims=True))


def panel(split):
    data = papers(split)
    cols = [np.load(column(split, m, "values")) for m in ["bge", "colbert", "ettin"]]
    names = ["bm25", "bge", "q4", "colbert", "ettin", "position", "length"]
    arrays = {k: [] for k in names}
    flags = []
    gold = []
    groups = []
    ids = []
    for p, _, _, part in group_indices(data):
        n, m = len(p.requests), len(p.docs)
        raw = np.column_stack([c[part] for c in cols]).reshape(n, m, -1)
        p0 = np.log1p(np.arange(m)).astype("f")
        p1 = np.log1p([len(s.split()) for s in p.docs]).astype("f")
        for k, name in enumerate(names):
            vals = raw[:, :, k] if k < 5 else np.broadcast_to([p0, p1][k - 5], (n, m))
            arrays[name].extend(vals)
        for i in range(n):
            g = np.zeros(m, bool)
            if p.gold[i]:
                g[list(p.gold[i])] = True
            gold.append(g)
            groups.append(p.id)
            ids.append(p.ids[i])
            flags.append(p.flags[i])
    use = [i for i, x in enumerate(gold) if x.any()]
    lengths = np.array([len(gold[i]) for i in use])

    def padded(x, normalize):
        buf = np.zeros((len(use), max(lengths)), dtype="f")
        for j, i in enumerate(use):
            y = x[i]
            buf[j, : len(y)] = (y - y.mean()) / max(y.std(), 1e-6) if normalize else y
        return buf

    out = {k: padded(v, True) for k, v in arrays.items()}
    out["cross"] = padded(arrays["ettin"], False).astype("d")
    out["truth"] = padded(gold, False)
    out["ok"] = np.arange(max(lengths))[None, :] < lengths[:, None]
    out["size"] = lengths
    for name, val in [("group", groups), ("id", ids), ("flag", flags)]:
        out[name] = np.asarray(val)[use]
    return out


def top(scores, k=3):
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def gather(a, idx):
    return np.take_along_axis(a, idx, axis=1)


def metrics(p, idx):
    target = p["truth"]
    hits = gather(target, idx)
    count = hits.sum(1)
    n = target.sum(1)
    return dict(
        hit1=hits[:, 0],
        hit3=(count > 0).astype(float),
        recall=count / n,
        complete=(count == n).astype(float),
    )


def base(p, opts):
    return np.where(p["ok"], sum(p[k] * w for k, w in opts.items()), -1e6)


def threshold(p, b, scale, center, maximum, k=3):
    """Use only the cross-encoder's own raw score for a document. No whole-list normalization."""
    order = np.argsort(-b, axis=1, kind="stable")
    rank = gather(b, order).astype("d")
    ll = -np.logaddexp(0.0, -scale * (gather(p["cross"], order) - center))
    final = rank + np.maximum(-maximum, ll)
    first = top(final, k)
    values = gather(final, first)
    # The number of initial upper bounds strictly greater than the final kth score
    # determines the reveal count, together with the last winning index for ties.
    count = np.maximum(first.max(1) + 1, (rank > values[:, -1:]).sum(1))
    idx = gather(order, first)
    assert np.all(count <= p["size"])
    return idx, count, order, final


def summarize(p, idx):
    x = metrics(p, idx)
    return {k: float(v.mean()) for k, v in x.items()}


def preference(metrics):
    return 0.60 * metrics["hit3"] + 0.25 * metrics["recall"] + 0.15 * metrics["hit1"]


def choose():
    p = panel("dev")
    params = {}
    for typ, cols in [("compact", ["q4"]), ("late", ["colbert", "q4"])]:
        pool = []
        for w in itertools.product([0, 0.15, 0.35, 0.65, 1, 1.5], repeat=len(cols) + 1):
            if not max(w):
                continue
            for pos, length in [(0, 0), (-0.15, 0), (-0.15, 0.2), (0, 0.2), (0, 0.4), (0.15, 0.15)]:
                cfg = dict(zip(["bm25", *cols], w, strict=True), position=pos, length=length)
                v = summarize(p, top(base(p, cfg)))
                pool.append((preference(v), cfg, v))
        value, cfg, metrics0 = max(pool, key=lambda x: x[0])
        params[typ] = cfg
        b = base(p, cfg)
        print(typ, "prior", cfg, metrics0, flush=True)
        fused = []
        for weight in [0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 4, 8]:
            v = summarize(p, top(np.where(p["ok"], weight * b + p["cross"], -1e6)))
            fused.append((preference(v), weight, v))
        a = max(fused, key=lambda x: x[0])
        params[typ + "_weight"] = a[1]
        print(typ, "linear", a, flush=True)
        trials = []
        for rate, center, cap in itertools.product(
            [0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 4.0, 8.0, 12.0],
            [-5.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0],
            [1, 2, 4, 8, 16, 128],
        ):
            idx, n, _, _ = threshold(p, b, rate, center, cap)
            v = summarize(p, idx)
            trials.append(
                dict(
                    rate=rate, center=center, cap=cap, reads=n.mean(), objective=preference(v), **v
                )
            )
        write("evidence_dev_" + typ, trials)
        for k in [4, 6, 8, 12, 1000]:
            best = max((r for r in trials if r["reads"] <= k), key=lambda r: r["objective"])
            print(typ, k, best, flush=True)
            params[typ + "_" + str(k)] = {key: best[key] for key in ["rate", "center", "cap"]}
    (OUT / "evidence.json").write_text(json.dumps(params, indent=2) + "\n")


def assess(split="test"):
    p = panel(split)
    params = json.loads((OUT / "evidence.json").read_text())
    rows = []
    decisions = {}
    routes = {}
    traces = []
    diff = []
    front = []
    counts = p["truth"].sum(1)
    allrows = np.ones(len(counts), bool)
    masks = {
        "all": allrows,
        "multi": counts > 1,
        "single": counts == 1,
        "fully_mapped": p["flag"] == "resolved",
    }
    if split == "novels":
        masks.update({g: p["group"] == g for g in np.unique(p["group"])})

    def add(name, idx, work):
        m = metrics(p, idx)
        decisions[name] = m
        work = np.broadcast_to(work, counts.shape)
        routes[name] = work
        for tag, z in masks.items():
            if not z.any():
                continue
            rows.append(
                dict(
                    group=tag,
                    method=name,
                    n=z.sum(),
                    reads=work[z].mean(),
                    p95=np.quantile(work[z], 0.95),
                    **{k: float(x[z].mean()) for k, x in m.items()},
                )
            )

    for k in ["bm25", "q4", "bge", "colbert", "ettin"]:
        add(k, top(base(p, {k: 1})), p["size"] if k == "ettin" else 0)
    add("hybrid", top(base(p, {"bge": 1, "bm25": 0.72})), 0)
    add("quant_hybrid", top(base(p, {"q4": 1, "bm25": 0.72})), 0)
    for typ in ["compact", "late"]:
        b = base(p, params[typ])
        order = np.argsort(-b, axis=1, kind="stable")
        add(typ, order[:, :3], 0)
        fixed_scores = gather(p["cross"] + params[typ + "_weight"] * b, order)
        fixed_scores = np.where(gather(p["ok"], order), fixed_scores, -1e6)
        add(typ + "_full", gather(order, top(fixed_scores)), p["size"])
        fixed = [typ, typ + "_full"]
        for k in [4, 5, 6, 7, 8, 10, 12, 16, 24, 32, 48]:
            s = typ + "_fixed" + str(k)
            add(s, gather(order, top(fixed_scores[:, :k])), np.minimum(k, p["size"]))
            fixed.append(s)
        for k in [4, 6, 8, 12, 1000]:
            name = typ + "_" + str(k)
            c = params[name]
            idx, n, o, final = threshold(p, b, c["rate"], c["center"], c["cap"])
            add(name, idx, n)
            full = gather(order, top(final))
            assert np.array_equal(idx, full)
            if k in [6, 8]:
                from src.flow import lazy

                for i in range(len(n)):
                    hi = p["size"][i]
                    prob = b[i, o[i, :hi]]
                    used = []

                    def observe(j, used=used, i=i, o=o, c=c):
                        used.append(j)
                        logit = p["cross"][i, o[i, j]]
                        return max(
                            -c["cap"], -np.logaddexp(0.0, -c["rate"] * (logit - c["center"]))
                        ), int(o[i, j])

                    chosen, depth = lazy(prob, observe, k=3)
                    assert (
                        [x[2] for x in chosen] == idx[i].tolist()
                        and depth == n[i]
                        and max(used) < depth
                    )
            for metric, x in decisions[name].items():
                a, lower_ci, u = bootstrap(x - decisions[typ + "_full"][metric], p["group"])
                diff.append(
                    dict(
                        policy=name,
                        baseline=typ + "_full",
                        metric=metric,
                        delta=a,
                        lo=lower_ci,
                        hi=u,
                    )
                )
                pool = fixed + ["ettin"]
                h, i, j, wt = hull(
                    [routes[v].mean() for v in pool],
                    [decisions[v][metric].mean() for v in pool],
                    n.mean(),
                )
                if split == "test":
                    a, lower_ci, u = bootstrap(
                        x - wt * decisions[pool[i]][metric] - (1 - wt) * decisions[pool[j]][metric],
                        p["group"],
                    )
                    front.append(
                        dict(
                            policy=name,
                            metric=metric,
                            reads=n.mean(),
                            left=pool[i],
                            right=pool[j],
                            left_weight=wt,
                            score=h,
                            delta=a,
                            lo=lower_ci,
                            hi=u,
                        )
                    )
    for i in range(len(counts)):
        for name in [
            "bm25",
            "bge",
            "colbert",
            "ettin",
            "hybrid",
            "compact",
            "late",
            "compact_6",
            "late_6",
            "compact_full",
            "late_full",
        ]:
            traces.append(
                dict(
                    source=p["group"][i],
                    question=p["id"][i],
                    mapping=p["flag"][i],
                    paragraphs=p["size"][i],
                    targets=int(counts[i]),
                    method=name,
                    reads=routes[name][i],
                    **{k: x[i] for k, x in decisions[name].items()},
                )
            )
    write("evidence_" + split, rows)
    write("evidence_" + split + "_traces", traces)
    if split == "test":
        write("evidence_" + split + "_paired", diff)
        write("evidence_" + split + "_hull", front)
    for r in rows:
        if r["group"] == "all" and "fixed" not in r["method"]:
            print(
                r["method"],
                *[round(r[k], 4) for k in ["reads", "hit1", "hit3", "recall", "complete"]],
            )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "choose":
            choose()
        else:
            assess(s)
