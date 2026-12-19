"""Tie-aware evidence scores and per-statement classification metrics."""

import numpy as np


def pr(y, x):
    """Average precision and highest-threshold precision attaining 80% recall."""
    y = np.asarray(y, dtype=bool)
    x = np.asarray(x)
    if x.ndim != 1 or x.shape != y.shape or not np.isfinite(x).all():
        raise ValueError("Invalid span report")
    if not y.any():
        return np.nan, np.nan
    o = np.argsort(-x.astype(float), kind="stable")
    last = np.flatnonzero(np.r_[x[o[1:]] != x[o[:-1]], True])
    tp = y[o].cumsum()[last]
    prec = tp / (last + 1)
    return float((np.diff(tp, prepend=0) @ prec) / tp[-1]), float(
        prec[np.searchsorted(5 * tp, 4 * tp[-1])]
    )


def classify(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if (
        y.shape != p.shape
        or y.ndim != 2
        or not (np.isin(y, [0, 1, 2]).all() and np.isin(p, [0, 1, 2]).all())
    ):
        raise ValueError("Class labels must be 0,1,2")
    out = {"acc": float((y == p).mean(0).mean())}
    for label, name in enumerate(("n", "e", "c")):
        actual = (y == label).sum(0)
        predicted = (p == label).sum(0)
        hit = ((y == label) & (p == label)).sum(0)
        valid = actual > 0
        out[name] = (
            float((2 * hit[valid] / (actual + predicted)[valid]).mean()) if valid.any() else np.nan
        )
        out[f"{name}_count"] = int(actual.sum())
        out[f"{name}_topics"] = int(valid.sum())
        out[f"{name}_pool"] = float(2 * hit.sum() / max(1, (actual + predicted).sum()))
    return out


def evaluate(book, answers, score, guess):
    if score.shape != answers.marked.shape or not np.isfinite(score).all():
        raise ValueError("Each span needs a score for every statement")
    out = classify(answers.tag, guess)
    pos = answers.tag != 0
    rows = [
        pr(answers.marked[book.rows[i], j], score[book.rows[i], j])[0]
        for i, j in zip(*pos.nonzero(), strict=True)
    ]
    mask = np.repeat(pos, np.diff(book.ptr), axis=0)
    out.update(
        mentioned=int(pos.sum()),
        map=float(np.mean(rows)),
        p80=pr(answers.marked[mask], score[mask])[1],
        p80all=pr(answers.marked.ravel(), score.ravel())[1],
    )
    out["mean"] = float(np.mean([out[k] for k in ("map", "p80", "acc", "e", "c")]))
    return out


def initial(book, pred):
    a = pred[..., 0].astype(float)
    pol = pred[..., 1]
    guess = []
    for row in book.rows:
        peak = a[row].max(0)
        g = (np.exp(a[row] - peak) * pol[row]).sum(0)
        guess.append(np.where(peak < 0, 0, np.where(g >= 0, 1, 2)))
    return a, np.array(guess, dtype=np.int8)
