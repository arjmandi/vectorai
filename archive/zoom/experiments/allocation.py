"""Does semantic zoom help recover distributed evidence under a total reading budget?"""

import json
import re

import numpy as np
from catboost import CatBoostClassifier

from src.allocate import assign, utility
from src.data import OUT

from .common import bootstrap, write
from .evidence_data import papers
from .evidence_study import base, gather, panel


def inputs(p, split):
    """All candidates have already been reranked. Does not reduce verifier calls."""
    doc_features = []
    qs = []
    for source in papers(split):
        for i, x in enumerate(source.requests):
            if not source.gold[i]:
                continue
            qs.append(
                [
                    len(x.split()),
                    int(
                        bool(
                            re.search(
                                r"\b(what|which|how|many|types|list|different|sets|main)\b",
                                x.lower(),
                            )
                        )
                    ),
                    int(bool(re.search(r"\b(do|does|did|is|are|has|was|were|can)\b", x.lower()))),
                    int(
                        bool(
                            re.search(
                                r"\b(baselines?|data|datasets?|results?|model[s]?|metrics?)\b",
                                x.lower(),
                            )
                        )
                    ),
                ]
            )
            doc_features.append(
                [
                    [j / len(source.docs), np.log1p(len(t.split())), int(j == 0)]
                    for j, t in enumerate(source.docs)
                ]
            )
    ok = p["ok"]
    n, m = ok.shape
    arr = [np.broadcast_to(v[:, None], ok.shape) for v in np.asarray(qs).T]
    arr.append(np.broadcast_to(np.log1p(p["size"][:, None]), ok.shape))
    doc = np.zeros((n, m, 3))
    for i, x in enumerate(doc_features):
        doc[i, : len(x)] = x
    arr.extend(doc.transpose(2, 0, 1))
    for name in ["bge", "q4", "bm25", "colbert", "cross", "ettin"]:
        a = p[name]
        s = np.where(ok, a, -1e6)
        order = np.argsort(-s, axis=1, kind="stable")
        r = np.argsort(order, axis=1)
        best = gather(s, order[:, :1])
        gap = best - gather(s, order[:, 1:2])
        arr.extend([a, r, a - best, np.broadcast_to(gap, ok.shape)])
    return np.stack(arr, -1).astype("f")


def learn(train, x, rows):
    valid = train["ok"] & rows[:, None]
    y = train["truth"][valid]
    model = CatBoostClassifier(
        iterations=160,
        depth=5,
        learning_rate=0.11,
        random_seed=6310,
        thread_count=3,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x[valid], y.astype(int))
    return model


def model_scores(net, p, x):
    a = net.predict(
        x.reshape(-1, x.shape[2]), prediction_type="RawFormulaVal", thread_count=1
    ).reshape(x.shape[:2])
    return np.where(p["ok"], a, -1e6)


def evaluate(p, order, size):
    ok = np.arange(order.shape[1])[None, :] < size[:, None]
    found = gather(p["truth"], order) * ok
    c = found.sum(1)
    m = p["truth"].sum(1)
    return dict(
        hit=(c > 0).astype(float), recall=c / m, complete=(c == m).astype(float), precision=c / size
    )


def tune():
    p = panel("dev")
    x = inputs(p, "dev")
    fold = np.unique(p["group"], return_inverse=True)[1] % 4
    raw = np.empty(p["truth"].shape)
    for k in range(4):
        net = learn(p, x, fold != k)
        raw[fold == k] = model_scores(net, p, x)[fold == k]
    net = learn(p, x, np.ones(len(x), bool))
    net.save_model(str(OUT / "allocation.cbm"))
    order = np.argsort(-raw, axis=1, kind="stable")
    rows = []
    for temp in [0.5, 0.75, 1, 1.25, 1.5, 2]:
        for norm in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]:
            gains = gather(utility(raw, p["ok"], temp, norm), order)
            sizes = assign(gains, p["size"], [len(gains) * k for k in [3, 6, 12]])
            for k, size in zip([3, 6, 12], sizes, strict=True):
                v = evaluate(p, order, size)
                rows.append(
                    dict(temp=temp, normalize=norm, budget=k, **{j: y.mean() for j, y in v.items()})
                )
    best = max(
        (r for r in rows if r["budget"] == 3),
        key=lambda r: 0.55 * r["recall"] + 0.25 * r["complete"] + 0.20 * r["hit"],
    )
    write("allocation_select", rows)
    (OUT / "allocation.json").write_text(
        json.dumps({k: best[k] for k in ["temp", "normalize"]}, indent=2) + "\n"
    )
    print(best, flush=True)


def test():
    p = panel("test")
    x = inputs(p, "test")
    net = CatBoostClassifier().load_model(str(OUT / "allocation.cbm"))
    raw = model_scores(net, p, x)
    options = json.loads((OUT / "allocation.json").read_text())
    mix = json.loads((OUT / "evidence.json").read_text())
    b = base(p, mix["late"])
    direct = np.where(p["ok"], p["cross"] + mix["late_weight"] * b, -1e6)
    values = {
        "learned": raw,
        "late_fusion": direct,
        "colbert": np.where(p["ok"], p["colbert"], -1e6),
        "ettin": np.where(p["ok"], p["cross"], -1e6),
    }
    len(x)
    truth = p["truth"].sum(1)
    masks = {"all": truth >= 1, "single": truth == 1, "multi": truth > 1, "many": truth > 3}
    slots = [1, 3, 6, 12]
    # Match the exact total count of a fixed top-k that clips short papers.
    counts = [int(np.minimum(p["size"], k).sum()) for k in slots]
    totals = []
    compare = []
    res = {}
    for tag, a in values.items():
        rank = np.argsort(-a, axis=1, kind="stable")
        policies = {"fixed": [np.minimum(k, p["size"]) for k in slots]}
        if tag == "learned":
            for key, params in [
                ("adaptive", (options["temp"], options["normalize"])),
                ("normalized", (1.0, 1.0)),
                ("raw", (1.0, 0.0)),
            ]:
                g = gather(utility(a, p["ok"], *params), rank)
                policies[key] = assign(g, p["size"], counts)
        else:
            prob = np.exp(a - a.max(axis=1, keepdims=True))
            g = gather(prob / np.maximum(1e-9, prob.sum(axis=1, keepdims=True)), rank)
            policies["softmax"] = assign(g, p["size"], counts)
        for label, sizes in policies.items():
            assert np.all(np.diff(np.asarray(sizes), axis=0) >= 0)
            for k, size in zip(slots, sizes, strict=True):
                y = evaluate(p, rank, size)
                method = tag + "_" + label
                res[method, k] = y
                lengths = np.expm1(gather(x[:, :, 6], rank))
                words = (lengths * (np.arange(rank.shape[1])[None, :] < size[:, None])).sum(1)
                for group, mask in masks.items():
                    totals.append(
                        dict(
                            method=method,
                            k=k,
                            group=group,
                            n=mask.sum(),
                            paragraphs=size[mask].mean(),
                            words=words[mask].mean(),
                            p95=np.quantile(size[mask], 0.95),
                            maximum=size[mask].max(),
                            **{s: q[mask].mean() for s, q in y.items()},
                        )
                    )
    for (method, k), values in res.items():
        if method == "learned_adaptive":
            continue
        for group in ["all", "multi"]:
            mask = masks[group]
            for metric in ["hit", "recall", "complete"]:
                a, lower_ci, u = bootstrap(
                    (res["learned_adaptive", k][metric] - values[metric])[mask],
                    p["group"][mask],
                    n=2500,
                )
                compare.append(
                    dict(
                        control=method, k=k, group=group, metric=metric, delta=a, lo=lower_ci, hi=u
                    )
                )
    write("allocation", totals)
    write("allocation_paired", compare)
    for r in totals:
        if r["group"] == "all" and r["k"] == 3:
            print(
                r["method"],
                *[round(r[k], 4) for k in ["paragraphs", "words", "hit", "recall", "complete"]],
            )


if __name__ == "__main__":
    tune()
    test()
