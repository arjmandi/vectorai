"""Edit-aware training only. Fit six passes on matched supervised examples."""

import numpy as np

from .guten import check
from .lilac import ANSWERS, structure
from .lilac_grade import normalized

SEED = 180713
EPOCHS = 6


def rate(j, steps):
    warmup = max(1, int(np.ceil(steps * 0.06)))
    return (
        0.00025
        * min((j + 1) / warmup, 1.0)
        * (1 - 0.9 * max(0, j + 1 - warmup) / max(1, steps - warmup))
    )


def labels(raw):
    t = [normalized(r["label"]) for r in raw]
    return np.array([ANSWERS.index(k) if k in ANSWERS else -1 for k in t], "i")


def dev_score(scores, raw):
    check(scores.shape == (len(raw), 4, 3) and np.isfinite(scores).all())
    success = scores[:, 1:].argmax(2) == labels(raw)[:, None]
    groups = structure(raw)
    full = np.array([success[list(v.values())].all(0) for v in groups.values()])
    hits = full.sum(0)
    return dict(
        n=len(raw),
        groups=len(groups),
        individual=success.sum(),
        coarse=hits[0],
        middle=hits[1],
        fine=hits[2],
    )


def choice(row):
    x = [int(row[k]) for k in ("coarse", "middle", "fine")]
    return sum(x), min(x), int(row["individual"]), -int(row["epoch"])


def blocked(lengths, rng, capacity):
    order = np.argsort(lengths + rng.uniform(0, 24, len(lengths)), kind="stable")
    batches = []
    start = 0
    while start < len(order):
        end = min(len(order), start + 4)
        while (
            end > start + 1 and (end - start) * 4 * int(lengths[order[start:end]].max()) > capacity
        ):
            end -= 1
        batches.append(order[start:end])
        start = end
    rng.shuffle(batches)
    return batches


def schedule(raw, p, capacity=2688):
    y = labels(raw)
    groups = structure(raw)
    ids = np.array([[g[j] for j in range(4)] for g in groups.values()])
    check(len(ids) * 4 == len(raw))
    indices = p.lookup[ids]
    length = p.length[indices]
    used = (y[ids] >= 0).any(1)
    rng = np.random.default_rng(SEED)
    phase = rng.permutation(len(ids)) % 3
    valid = np.flatnonzero(used)
    for epoch in range(EPOCHS):
        width = 1 + (phase + epoch) % 3
        loc = indices[np.arange(len(ids)), :, width]
        sizes = length[np.arange(len(ids)), :, width].max(1)
        plan = []
        stats = np.zeros((len(raw), 4), "i")
        for batch in blocked(sizes[used], rng, capacity):
            g = valid[batch]
            examples = ids[g].ravel()
            target = y[examples]
            visible = target >= 0
            scramble = np.arange(len(target), dtype="i")
            scramble[visible] = rng.permutation(scramble[visible])
            stats[examples, np.repeat(width[g], 4)] += 1
            plan.append((loc[g].ravel(), target, scramble))
        check(stats.sum() == 4 * len(valid) and stats.sum(1).max() == 1 and stats[:, 0].sum() == 0)
        yield plan, stats


def batches(length, batch=16):
    check(len(length) > 0 and batch > 0)
    order = np.argsort(length, kind="stable")
    for start in range(0, len(order), batch):
        yield order[start : start + batch]
