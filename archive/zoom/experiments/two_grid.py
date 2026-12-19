"""Training diagnostics and the held-out model selection grid for 2Wiki."""

import sys
from itertools import batched
from time import perf_counter

import numpy as np
import orjson
import pandas as pd

from src.two_edges import count, decide, proposal
from src.two_memory import Vocabulary
from src.two_refine import OBSERVED, refine, round16
from src.two_sentences import conditional, metric, replies
from src.two_titles import Network
from src.twowiki import HOME

from .common import write
from .two_refine import first
from .two_titles import get, predict, tasks


def documents(nets, c, t):
    cuts = predict(c, [np.vstack([v.count_features() for v in nets])])[0]
    scores = predict(t, [v.features() for v in nets])
    bundles = []
    for v, logits, val in zip(nets, scores, cuts, strict=True):
        k = count(v, val)
        ids = np.argsort(-logits, kind="stable")
        gap = np.inf if k >= v.n else logits[ids[k - 1]] - logits[ids[k]]
        bundles.append((ids[:k], logits, val, gap))
    return bundles


def bridges(nets, bundles, model, gap):
    paths = [
        proposal(v, scores, len(ids), gap)
        for v, (ids, scores, _, _) in zip(nets, bundles, strict=True)
    ]
    edges = [p.features(v) for v, p in zip(nets, paths, strict=True) if p]
    results = iter(predict(model, edges) if edges else [])
    return [(p, next(results)) if p else (None, None) for p in paths]


def titles(nets, group, bundles, model):
    output = []
    for (q, key), v, (ids, logits, cs, gap), (path, edge) in zip(
        group, nets, bundles, bridges(nets, bundles, model, np.inf), strict=True
    ):
        true = {t for t, _ in key}
        chosen = v.nameset(ids)
        basic = v.nameset(np.argsort(-logits, kind="stable")[: (4 if cs > 0 else 2)])
        row = dict(
            n=1,
            bid=q.qid[:16],
            count=int(len(ids) == len(true)),
            four=int(len(true) == 4),
            base=int(basic == true),
            direct=int(chosen == true),
            eligible=int(bool(path)),
        )
        for limit in [0.5, 1, 2, 4, 8, 1000]:
            row[f"routing_{limit}"] = int(bool(path) and gap <= limit)
        for lam in [0, 0.25, 0.5, 0.75, 1]:
            for method in ["matching", "marginal", "separate"]:
                use = decide(path, edge, logits, lam, method) if path else ids
                hit = int(v.nameset(use) == true)
                row[f"{method}_{lam}"] = hit
                if method == "matching":
                    for limit in [0.5, 1, 2, 4, 8]:
                        row[f"gate_{lam}_{limit}"] = hit if gap <= limit else row["direct"]
        output.append(row)
    return output


def lines(nets, group, bundles, models, memory, strategy):
    start, vocab, lookup, link = models
    ids = [row[0] for row in bundles]
    if strategy is not None:
        weight, gate = strategy
        paths = bridges(nets, bundles, link, gate)
        for j, (path, edge) in enumerate(paths):
            if path:
                ids[j] = decide(path, edge, bundles[j][1], weight)
    inputs = [conditional(v, chosen) for v, chosen in zip(nets, ids, strict=True)]
    source = [round16(f) for f, _ in inputs]
    odds = predict(start, source)
    features = [
        refine(v, chosen, f, o, memory)
        for v, chosen, f, o in zip(nets, ids, source, odds, strict=True)
    ]
    text = predict(vocab, [x[:, :-OBSERVED] for x in features])
    observed = predict(lookup, features)
    rows, errors = [], []
    for i, ((q, key), v, (_, addr)) in enumerate(zip(group, nets, inputs, strict=True)):
        tops = v.nameset(ids[i])
        possible = {t: len(doc) for t, doc in zip(v.names, v.sentences, strict=True)}
        mem = features[i][:, -OBSERVED:]
        row = dict(
            n=1,
            bid=q.qid[:16],
            available=int(all(0 <= j < possible.get(t, 0) for t, j in key)),
            four=int(len({t for t, _ in key}) == 4),
            correct=int({t for t, _ in key} == tops),
            seen=int(mem[:, 0].max() > 0),
            full=int(mem[:, 0].min() > 0),
        )
        for label, scores in [
            ("first", np.array([-j for t, j in addr])),
            ("basic", odds[i]),
            ("vocab", text[i]),
            ("lookup", observed[i]),
            ("recall", np.where(mem[:, 0] > 0, (mem[:, 2] - 0.5) * 10, odds[i])),
        ]:
            for j, margin in enumerate([-1, 0, 0.5, 1, 1.5, 2, 4, 1e5]):
                use = replies(addr, scores, margin)
                em, f1, _, _ = metric(use, key)
                row[f"{label}_{j}"] = em
                row[f"f1_{label}_{j}"] = f1
                if label == "lookup" and j == 3 and not em:
                    errors.append(
                        dict(
                            qid=q.qid,
                            missing=sorted(key - use),
                            extra=sorted(use - key),
                            seen=row["seen"],
                            full=row["full"],
                            article=row["correct"],
                            available=row["available"],
                        )
                    )
        rows.append(row)
    return rows, errors


def main(job, release, split="probe", *args):
    if split not in ("probe", "control"):
        raise ValueError("This grid is for training diagnostics only")
    c, t = get("count-fit"), get("title-fit")
    link = get("transition") if args or job == "titles" else None
    if job == "lines":
        memory = Vocabulary.load(release)
        models = first(release), get(f"vocab-{release}"), get(f"lookup-{release}"), link
        strategy = tuple(map(float, args)) if args else None
    data = []
    errors = []
    tick = perf_counter()
    for i, group in enumerate(batched(tasks(split, release=release), 128)):
        nets = [Network(q) for q, _ in group]
        bundles = documents(nets, c, t)
        if job == "titles":
            data.extend(titles(nets, group, bundles, link))
        elif job == "lines":
            measures, issues = lines(nets, group, bundles, models, memory, strategy)
            data.extend(measures)
            errors.extend(issues)
        else:
            raise ValueError(job)
        if i % 20 == 0:
            print(job, i, len(data), round(perf_counter() - tick, 3), flush=True)
    arm = "base" if not args else "links"
    file = f"twowiki_{job}_{release}_{split}_{arm}"
    if errors:
        (HOME / (file + "-issues.json")).write_bytes(orjson.dumps(errors))
    df = pd.DataFrame(data).drop(columns="bid")
    stats = pd.DataFrame(
        {name: part.sum() / len(part) for name, part in groups(df, job) if len(part)}
    )
    print(stats.round(6).to_string())
    write(file, [dict(metric=k, **values) for k, values in stats.to_dict("index").items()])
    write(file + "_n", [dict(group=k, n=len(part)) for k, part in groups(df, job)])


def groups(df, job):
    yield "all", df
    yield "short", df[df.four == 0]
    yield "long", df[df.four == 1]
    if job == "lines":
        yield "available", df[df.available == 1]
        yield "unseen", df[df.seen == 0]
        yield "partial", df[(df.seen == 1) & (df.full == 0)]
        yield "full", df[df.full == 1]


if __name__ == "__main__":
    main(*sys.argv[1:])
