"""Matched AP, thresholded evidence, complete sets and paired document resampling."""

import numpy as np

from .clause_metric import pr
from .opinion_scores import columns


def facts(book, answers, score, polarity, tau, masks):
    if score.shape != answers.marked.shape or not np.isfinite(score).all():
        raise ValueError("Check every score")
    loc = np.repeat(np.arange(len(book)), np.diff(book.ptr))
    if polarity.shape != score.shape or not np.isin(polarity, [1, 2]).all():
        raise ValueError("Each span needs a polarity")
    gold = answers.marked
    mentioned = answers.tag > 0
    predicted = score >= tau
    tp = gold & predicted
    precise = tp & (answers.tag[loc] == polarity)

    def sum_docs(v):
        return np.add.reduceat(v, book.ptr[:-1], axis=0).sum(axis=1)

    def found(v):
        return np.maximum.reduceat(v, book.ptr[:-1], axis=0)

    hold = dict(
        tp=sum_docs(tp),
        proper=sum_docs(precise),
        n_mark=sum_docs(gold),
        shown=sum_docs(predicted),
        silent=(~mentioned).sum(1),
        mentioned=mentioned.sum(1),
        claims=np.full(len(book), mentioned.shape[1]),
        triggered=(found(predicted) & ~mentioned).sum(1),
        hit=found(tp).sum(1),
        full=(~found(gold & ~predicted) & mentioned).sum(1),
    )
    v = np.zeros(len(book))
    score80 = np.zeros_like(v)
    for i, j in zip(*mentioned.nonzero(), strict=True):
        ap, w = pr(gold[book.rows[i], j], score[book.rows[i], j])
        v[i] += ap
        score80[i] += w
    hold["pair_ap"] = v
    hold["pair_p80"] = score80
    for name, z in masks.items():
        g = columns(book, answers, z)
        correct = g["complete"] & mentioned[:, :, None]
        hold[name] = correct.mean(-1).sum(1)
        hold[name + "_words"] = g["words"].mean(-1).sum(1)
        for k, b in enumerate((48, 112, 224)):
            hold[f"{name}_{b}"] = correct[:, :, k].sum(1)
    return hold


def averages(f, w):
    v = {k: w @ a.astype(float) for k, a in f.items()}
    y = v["n_mark"]
    h = v["tp"]
    n = v["shown"]
    den = v["mentioned"]
    out = dict(
        precision=h / np.maximum(n, 1),
        recall=h / np.maximum(y, 1),
        f1=2 * h / np.maximum(n + y, 1),
        signed=2 * v["proper"] / np.maximum(n + y, 1),
        false=v["triggered"] / np.maximum(v["silent"], 1),
        hit=v["hit"] / np.maximum(den, 1),
        all_required=v["full"] / np.maximum(den, 1),
        pair_ap=v["pair_ap"] / np.maximum(den, 1),
        pair_p80=v["pair_p80"] / np.maximum(den, 1),
    )
    for k, item in v.items():
        if k.startswith(("add", "rank", "native")):
            out[k] = item / (v["claims"] if k.endswith("words") else np.maximum(den, 1))
    return out


def pooled_ap(ids, y, x, counts):
    """Exact resampled AP including score ties. Each rank needs only per-document counts."""
    if len(x) == 0 or not y.any():
        return np.full(len(counts), np.nan)
    desc = np.argsort(-x.astype(float), kind="stable")
    locations = desc[y[desc]]
    keys = -x[locations].astype(float)
    head = np.r_[True, keys[1:] != keys[:-1]]
    levels = keys[head]
    end = np.r_[np.flatnonzero(head)[1:] - 1, len(keys) - 1]
    positions = np.searchsorted(levels, -x, side="left")
    totals = np.zeros((len(levels) + 1, counts.shape[1]), np.int32)
    np.add.at(totals, (positions, ids), 1)
    np.cumsum(totals, axis=0, out=totals)
    output = np.empty(len(counts))
    for j in range(0, len(counts), 128):
        w = counts[j : j + 128]
        positives = np.cumsum(w[:, ids[locations]], axis=1)[:, end]
        denom = np.einsum("nd,td->nt", w, totals[:-1], dtype=np.float64, optimize=True)
        a = (positives * np.diff(positives, axis=1, prepend=0) / np.maximum(denom, 1)).sum(1)
        width = positives[:, -1]
        output[j : j + len(w)] = np.where(width > 0, a / np.maximum(width, 1), np.nan)
    return output


def macro_resample(book, answers, score, draw):
    loc = np.repeat(np.arange(len(book)), np.diff(book.ptr))
    result = []
    for j in range(len(book.keys)):
        keep = answers.tag[loc, j] != 0
        result.append(pooled_ap(loc[keep], answers.marked[keep, j], score[keep, j], draw))
    return np.nanmean(np.stack(result), axis=0)


def ranking(book, answers, score, idx):
    loc = np.repeat(np.arange(len(book)), np.diff(book.ptr))
    keep = idx[loc]
    positive = (answers.tag[loc] != 0) & keep[:, None]
    y = answers.marked
    micro = pr(y[positive], score[positive])
    macro = np.array([pr(y[t, j], score[t, j]) for j, t in enumerate(positive.T)])
    full = pr(y[keep].ravel(), score[keep].ravel())
    return dict(
        pooled_ap=micro[0],
        pooled_p80=micro[1],
        topic_ap=float(np.nanmean(macro[:, 0])),
        topic_p80=float(np.nanmean(macro[:, 1])),
        all_ap=full[0],
        all_p80=full[1],
    )


def summarize(book, answers, score, idx, values, conditional=None):
    if idx.dtype != bool or idx.shape != (len(book),):
        raise ValueError("Invalid subset")
    row = averages(values, idx)
    row.update(ranking(book, answers, score, idx))
    alt = ranking(book, answers, conditional, idx) if conditional is not None else {}
    row.update(
        {
            "conditional_" + k: alt.get(k, np.nan)
            for k in ("topic_ap", "topic_p80", "pooled_ap", "pooled_p80")
        }
    )
    row.update(
        {
            name: values[name][idx].sum()
            for name in ("tp", "proper", "n_mark", "shown", "silent", "mentioned", "claims")
        }
    )
    return row


def resample(book, ans, score, idx, values, n=5000, seed=288):
    kept = np.flatnonzero(idx)
    weights = np.zeros((n, len(idx)), np.int32)
    weights[:, kept] = np.random.default_rng(seed).multinomial(
        len(kept), np.full(len(kept), 1 / len(kept)), size=n
    )
    stats = averages(values, weights)
    stats["topic_ap"] = macro_resample(book, ans, score, weights)
    return stats
