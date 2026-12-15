"""Replay immutable predictors and planners on independent inventories of questions."""

import sys
from collections import defaultdict
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score

from src.checklist_cuad import features as block_features
from src.checklist_grade import PRIMARY, SCHEDULES, aggregate, grade, resample
from src.checklist_multi import features, load_multi
from src.checklists import HOME, checksum, cuad, multirc, sources
from src.transfer_display import all_views

from .checklist_fit import predict
from .common import write


def known(panel, split):
    if panel == "cuad":
        docs = sources("train")[0]
        return {checksum(doc["context"]) for doc in docs.values()}
    names = {req.fingerprint for req, _ in multirc("train")}
    if split == "test":
        names.update(r.fingerprint for r, _ in multirc("val"))
    return names


def score_inputs(panel, data, split):
    if panel == "cuad":
        model = predict("cuad")
        for req, _ in data:
            start = perf_counter()
            x, seen = block_features(req)
            p = model(x)
            yield {"cuad": p}, {"cuad": p, "best": x[:, :, 0]}, seen, perf_counter() - start
    else:
        inputs, receipt = load_multi([r for r, _ in data], split)
        write(f"checklist_{split}_encoding", [receipt])
        heads = {name: predict(name) for name in ("both", "shared")}
        for (req, _), (doc, ask, cross) in zip(data, inputs, strict=True):
            start = perf_counter()
            prob = {}
            for name, f in heads.items():
                x, bge = features(req, doc, ask, cross if name == "both" else None)
                prob[name] = f(x)
            yield prob, {**prob, "cross": cross, "bge": bge}, None, perf_counter() - start


def diagnostic(ratings, key, seen):
    """Micro signal diagnostics. The choice of k=2,4,8 never depends on annotation count."""
    rows = []
    for name, a in ratings.items():
        m = key.marked(len(a))
        part = dict(name=name, pairs=m.size, required=m.sum(), positive=m.any(0).sum())
        part["ap"] = average_precision_score(m.ravel(), a.ravel()) if m.any() else np.nan
        part["brier"] = np.square(a - m).mean() if name in ("both", "shared", "cuad") else np.nan
        if seen is not None:
            part["offered"] = seen.sum()
            part["found"] = (seen & m).sum()
            part["offered_complete"] = ((seen | ~m).all(0) & m.any(0)).sum()
        order = np.argsort(-a, axis=0, kind="stable")[:8]
        keep = np.take_along_axis(m, order, axis=0)
        for k in (2, 4, 8):
            part[f"all{k}"] = ((keep[:k].sum(0) == m.sum(0)) & m.any(0)).sum()
            part[f"some{k}"] = keep[:k].any(0).sum()
        rows.append(part)
    return rows


def run(panel, split):
    if panel not in ("cuad", "multirc") or split not in ("test", "val"):
        raise ValueError("Check transfer set")
    if panel == "cuad" and split != "test":
        raise ValueError("The selection contracts were used for fitting")
    data = (cuad if panel == "cuad" else multirc)(split)
    prior = known(panel, split)
    fresh = np.array([req.fingerprint not in prior for req, _ in data])
    groups = {"official": np.arange(len(data)), "novel": np.flatnonzero(fresh)}
    sig = len(set(req.fingerprint for req, _ in data))
    prefix = f"checklist_{panel}_{split}_"
    docs, work, performance, scores, diffs = [], [], [], [], []
    cases = defaultdict(list)
    inputs = score_inputs(panel, data, split)
    start = perf_counter()
    saved = defaultdict(list)
    for i, ((req, answer), (p, baselines, seen, t)) in enumerate(zip(data, inputs, strict=True)):
        cost = req.cost
        performance.extend(
            dict(doc=i, fresh=bool(fresh[i]), **r) for r in diagnostic(baselines, answer, seen)
        )
        for name, prediction in p.items():
            saved[name].append(prediction.ravel())
            for widths, caps in SCHEDULES.items():
                begin = perf_counter()
                displays, bill = all_views(prediction, cost, caps, cells=panel == "cuad")
                elapsed = perf_counter() - begin
                rows = grade(cost, answer, displays, bill, caps)
                meta = dict(doc=i, fresh=bool(fresh[i]), model=name, widths=widths)
                cases[name, widths].append(rows)
                docs.extend(dict(**meta, **row) for row in rows)
                work.append(
                    dict(
                        **meta,
                        source_words=cost.sum(),
                        places=req.shape[0],
                        asks=req.shape[1],
                        seconds=elapsed,
                        common_features=t,
                        budget=bill.sum(),
                        unique_sources=sig,
                    )
                )
        if (i + 1) % 10 == 0:
            print(panel, split, i + 1, len(data), round(perf_counter() - start, 3), flush=True)
    np.savez_compressed(
        HOME / f"{panel}-{split}-predictions.npz",
        **{name: np.concatenate(rows) for name, rows in saved.items()},
    )
    for mode, idx in groups.items():
        if not len(idx):
            continue
        w = resample(len(idx), 14131 + int(panel == "cuad"))
        for (name, widths), batch in cases.items():
            main = (
                mode == "official"
                and split == "test"
                and widths == panel
                and name == PRIMARY[panel]
            )
            a, b = aggregate([batch[i] for i in idx], w, main)
            meta = dict(panel=mode, model=name, widths=widths)
            scores.extend(dict(**meta, **q) for q in a)
            diffs.extend(dict(**meta, **q) for q in b)
    for label, rows in [
        ("scores", scores),
        ("effects", diffs),
        ("ranking", performance),
        ("docs", docs),
        ("time", work),
    ]:
        write(prefix + label, rows)
    primary = [r for r in diffs if r["primary"]]
    if len(primary) != 4 * (split == "test"):
        raise ValueError("Incorrect family of primary tests")
    for r in primary:
        print(r["control"], r["metric"], r["change"], r["low"], r["high"])
    print(panel, split, len(data), sig, int(fresh.sum()), round(perf_counter() - start, 3))


if __name__ == "__main__":
    run(*sys.argv[1:])
