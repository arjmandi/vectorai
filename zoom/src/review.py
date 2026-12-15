"""Aggregate entailment predictions and stop early on a threshold of unsupported claims."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .corroborate import detail, extremes, moving, relax


def paired_rows(meta, logits):
    meta = np.asarray(meta, float)
    logits = np.asarray(logits, float)
    if (
        meta.ndim != 2
        or meta.shape[1] != 8
        or not len(meta)
        or len(meta) % 2
        or logits.shape != (len(meta), 3)
        or not np.isfinite(logits).all()
        or not np.isfinite(meta).all()
        or not (meta[::2, 0] == 0).all()
        or not (meta[1::2, 0] == 1).all()
        or not (meta[::2, 4] == meta[1::2, 4]).all()
        or not (meta[:, 1] > 0).all()
    ):
        raise ValueError("Expected pairs of original and alternative source windows")
    return meta.reshape(-1, 2, 8), logits.reshape(-1, 2, 3)


def aggregate(meta, logits):
    """Use one independent summary row. Do not mix scores across drafts or sources."""
    windows, scores = paired_rows(meta, logits)
    probs = softmax(scores, axis=-1)
    n = len(windows)
    entail = probs[:, :, 0]
    contradict = probs[:, :, 2]
    best = entail.max(1)
    worst = contradict.max(1)
    p = windows[:, :, 2] / windows[:, :, 1]
    margins = scores[:, :, 0] - scores[:, :, 1:].max(2)
    conflicts = scores[:, :, 2] - scores[:, :, :2].max(2)
    first = np.column_stack([probs[:, 0], margins[:, 0], conflicts[:, 0]])
    evidence = np.column_stack(
        [
            first,
            probs[:, 1],
            margins[:, 1],
            conflicts[:, 1],
            best,
            worst,
            best - worst,
            entail.min(1),
            contradict.min(1),
            best - entail[:, 0],
            worst - contradict[:, 0],
            probs[:, :, 1].min(1),
            margins.max(1),
            conflicts.max(1),
            scores[:, :, 0].max(1),
            scores[:, :, 2].max(1),
            best < 0.1,
            best < 0.3,
            best < 0.5,
            best < 0.7,
            best < 0.9,
            worst > 0.1,
            worst > 0.3,
            worst > 0.5,
            worst > 0.7,
            worst > 0.9,
        ]
    )
    relative = np.arange(n) / max(n - 1, 1)
    retrieval = np.column_stack(
        [
            windows[:, 0, 4],
            p,
            windows[:, :, 5],
            windows[:, :, 6],
            windows[:, 0, 6] - windows[:, 1, 6],
            abs(p[:, 0] - p[:, 1]),
            abs(p[:, 0] - relative),
            np.diff(p[:, 0], prepend=p[0, 0]),
            abs(np.diff(p[:, 0], prepend=p[0, 0])),
        ]
    )
    position = p[np.arange(n), entail.argmax(1)]
    relation = np.column_stack(
        [
            best * windows[:, 0, 6],
            worst * windows[:, 0, 6],
            position,
            abs(position - relative),
            abs(np.diff(position, prepend=position[0])),
            best * windows[:, 0, 4],
            worst * windows[:, 0, 4],
            (best < 0.1) & (worst > 0.3),
            best * (1 - worst),
        ]
    )
    scan, flow = [], []
    raw = np.column_stack(
        [best, worst, margins.max(1), conflicts.max(1), probs[:, 0], relation, retrieval[:, -1]]
    )
    for r in (1, 2, 4):
        for target, v in ((scan, moving(raw, 2 * r)), (flow, relax(raw, r * r))):
            target.extend([detail(v), detail(raw - v)])
    return dict(
        first=extremes(first),
        evidence=extremes(evidence),
        retrieve=np.r_[n, windows[0, 0, 1], extremes(retrieval)],
        relation=extremes(relation),
        nscan=np.hstack(scan),
        nflow=np.hstack(flow),
        raw=np.array(
            [
                1.0 - best.mean(),
                1.0 - best.min(),
                worst.mean(),
                worst.max(),
                1.0 - entail[:, 0].mean(),
                contradict[:, 0].mean(),
                1.0 - np.mean(best - worst),
                1.0 - np.min(best - worst),
            ]
        ),
    )


def cheap(meta):
    """Features known before calling the NLI reader, one vector per claim."""
    w, _ = paired_rows(meta, np.zeros((len(meta), 3)))
    p = w[:, :, 2] / w[:, :, 1]
    index = np.arange(len(w)) / max(1, len(w) - 1)
    x = np.column_stack(
        [
            w[:, 0, 4],
            w[:, 0, 1],
            p,
            w[:, :, 5],
            w[:, :, 6],
            w[:, :, 7],
            w[:, 0, 6] - w[:, 1, 6],
            abs(p[:, 0] - p[:, 1]),
            abs(p - index[:, None]),
            index,
            np.diff(p[:, 0], prepend=p[0, 0]),
            w[:, :, 6] - w[:, :, 6].mean(0),
        ]
    )
    return np.ascontiguousarray(x, "f")


def chooser(probability, count, cost):
    """Choose one whole independent claim test using the k-of-n intersection rule."""
    p = np.asarray(probability, float)
    c = np.asarray(cost, float)
    if (
        p.ndim != 1
        or c.shape != p.shape
        or not 1 <= count <= len(p)
        or not np.isfinite(c).all()
        or not ((p >= 0) & (p <= 1)).all()
        or (c <= 0).any()
    ):
        raise ValueError("Check prior, cost and required failures")
    with np.errstate(divide="ignore"):
        yes = np.argsort(c / p, kind="stable")[:count]
        no = np.argsort(c / (1.0 - p), kind="stable")[: len(p) - count + 1]
    active = np.zeros(len(p), bool)
    active[no] = True
    return int(yes[active[yes]][0])


@dataclass
class Verdict:
    flag: bool
    read: tuple
    claims: int
    tokens: int


def inspect(probe, probability, hit, length, goal, mode="adaptive"):
    """Read both windows of a claim only if the first fails, with early global exit.

    The verdict uses only individual binary probe results. Predictions choose order.
    A positive probe means entailment. A positive final verdict means review.
    """
    p = np.asarray(probability, float)
    hit = np.asarray(hit, float)
    size = np.asarray(length, int)
    n = len(p)
    if (
        p.shape != (n,)
        or hit.shape != (n, 2)
        or size.shape != hit.shape
        or not 1 <= goal <= n
        or not ((p >= 0) & (p <= 1)).all()
        or not ((hit >= 0) & (hit <= 1)).all()
        or not (size > 0).all()
    ):
        raise ValueError("Invalid collection of two-window claims")
    if mode not in ("original", "risk", "pass", "adaptive", "overlap"):
        raise ValueError("Unknown stopping strategy")
    cost = size + (1 - hit) * size[:, ::-1]
    first = cost.argmin(1) if mode in ("adaptive", "pass", "risk") else np.zeros(n, int)
    mean_cost = cost[np.arange(n), first]
    live = np.arange(n)
    if mode in ("risk", "overlap", "pass"):
        priority = (1.0 - p) if mode == "pass" else p
        live = np.argsort(-priority / mean_cost, kind="stable")
    todo = goal
    history = []
    while todo and todo <= len(live):
        t = chooser(p[live], todo, mean_cost[live]) if mode == "adaptive" else 0
        i = int(live[t])
        j = int(first[i])
        history.append((i, j))
        if not probe(i, j):
            history.append((i, 1 - j))
            if not probe(i, 1 - j):
                todo -= 1
        live = np.delete(live, t)
    return Verdict(todo == 0, tuple(history), n - len(live), sum(int(size[x]) for x in history))


def hindsight(hit, length, goal):
    """Minimum observed token cost of a proof when the outcomes are already known."""
    hit = np.asarray(hit, bool)
    size = np.asarray(length, int)
    if (
        hit.ndim != 2
        or hit.shape[1] != 2
        or hit.shape != size.shape
        or not (size > 0).all()
        or not 1 <= goal <= len(hit)
    ):
        raise ValueError("Expected two positive costs per claim and an attainable goal")
    passed = hit.any(1)
    if (~passed).sum() >= goal:
        return int(np.sort(size[~passed].sum(1))[:goal].sum())
    price = np.min(np.where(hit, size, np.inf), axis=1)
    return int(np.sort(price)[: len(hit) - goal + 1].sum())
