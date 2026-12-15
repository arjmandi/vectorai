"""Mechanism-matched adaptations of published stopping rules on the saved score panels."""

import numpy as np

from src.data import CACHE
from src.read import NULL, SCORE

from .common import Trial, bootstrap, hull, write
from .evidence_study import gather, panel


def steepest(scores, lengths, buffer=5):
    """Use the largest adjacent drop in the leading 90% and add a safety buffer."""
    n, m = scores.shape
    if m < 2:
        return np.ones(n, int)
    valid = np.arange(1, m)[None, :] < np.maximum(2, np.floor(0.9 * lengths).astype(int))[:, None]
    drop = np.where(valid, -np.diff(scores, axis=1), -np.inf)
    return np.minimum(lengths, drop.argmax(1) + 1 + buffer)


def margin(scores, lengths, delta=0.1, minimum=2, maximum=10):
    """First min-max normalized gap exceeding delta at or beyond the floor."""
    n, m = scores.shape
    depth = np.minimum(lengths, maximum)
    width = min(m, maximum)
    denom = scores[:, 0] - scores[np.arange(n), depth - 1]
    gap = -np.diff(scores[:, :width], axis=1) / np.maximum(denom[:, None], 1.0e-10)
    r = np.arange(1, width)[None, :]
    crossing = (gap > delta) & (r >= minimum) & (r < depth[:, None])
    return np.minimum(depth, np.where(crossing, r, maximum).min(1) if width > 1 else depth)


def policies(s, lengths):
    for b in [0, 1, 2, 5]:
        yield f"steepest+{b}", steepest(s, lengths, b)
    for minimum in [1, 2]:
        for d in [0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]:
            yield f"margin-{minimum}-{d}", margin(s, lengths, d, minimum)


def qa():
    t = Trial("test")
    small = t.p
    s = small + 1.5 * (t.o[:, :, SCORE] - 0.5 * t.o[:, :, NULL])
    tables = []
    dec = {}

    def add(name, n, score=s, trial=t):
        m = np.broadcast_to(n, (len(s),))
        w = np.where(np.arange(8)[None, :] < m[:, None], score, -np.inf).argmax(1)
        dec[name] = trial.support[trial.i, w]
        tables.append(dict(method=name, **trial.measure(w, m)))

    rank = np.load(CACHE / "test-rank.npz")
    q = np.load(CACHE / "test-bge-queries.npy")
    d = np.load(CACHE / "test-bge-docs.npy")
    baseline = Trial("test", rank="bge")
    logits = baseline.o[:, :, SCORE] - 0.5 * baseline.o[:, :, NULL]
    base = logits - np.log(np.arange(8) + 1) * 1.5
    scores = (q[:, None, :] * d[rank["bge"][:, :8]]).sum(-1)
    sizes = np.full(len(s), 8)
    for k in range(1, 9):
        add(f"fixed{k}", k)
    for label, values in [("prior", t.p), ("cosine", scores)]:
        for name, n in policies(values, sizes):
            if label == "prior":
                add(label + "_" + name, n)
            else:
                add(label + "_" + name, n, base, baseline)
    write("routing_control", tables)
    import json

    from src.data import OUT
    from src.flow import penalty, replay

    from .bounded import policies as bounded

    methods = {
        "balanced": replay(t.p, penalty(t.o, 1.5, 14, 0.5)),
        "two-1.7": bounded(t, json.loads((OUT / "bounded.json").read_text())["two-1.7"]),
    }
    detail = []
    for name, (w, dep) in methods.items():
        value, j, k, mix = hull(
            [r["reads"] for r in tables], [r["grounded"] for r in tables], dep.mean()
        )
        left = tables[j]["method"]
        right = tables[k]["method"]
        delta = t.support[t.i, w] - mix * dec[left] - (1 - mix) * dec[right]
        point, lo, hi = bootstrap(delta, t.cluster)
        detail.append(
            dict(
                method=name,
                reads=dep.mean(),
                left=left,
                right=right,
                weight=mix,
                control=value,
                delta=point,
                lo=lo,
                hi=hi,
            )
        )
    write("routing_paired", detail)


def qasper():
    p = panel("test")
    target = p["truth"]
    rows = []
    for name in ["bge", "colbert", "cross"]:
        weights = np.where(p["ok"], p[name], -1.0e6)
        order = (-weights).argsort(1, kind="stable")
        x = gather(weights, order)
        lens = p["size"]
        hits = gather(target, order)
        for tag, n in policies(x, lens):
            count = (hits * (np.arange(x.shape[1])[None, :] < n[:, None])).sum(1)
            total = target.sum(1)
            rows.append(
                dict(
                    score=name,
                    method=tag,
                    n=len(n),
                    mean=n.mean(),
                    p95=np.quantile(n, 0.95),
                    hit=(count > 0).mean(),
                    recall=(count / total).mean(),
                    complete=(count == total).mean(),
                )
            )
    write("routing_qasper", rows)


if __name__ == "__main__":
    qa()
    qasper()
