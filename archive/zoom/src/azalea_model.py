"""Estimate a measure of whole supporting intervals, conditional on their source region."""

from dataclasses import replace

import numpy as np

from .azalea_words import KINDS
from .guten import check
from .guten_estimate import Examples
from .guten_features import feature_rows

MODES = ("direct", "joint")
KERNELS = ("near", "exact")
LABELS = ("inside", "beginning", "ending", "centered")


def align(z, d, v):
    """Match the eight paid regions to the immutable order of 32 old proposals."""
    keep = z["keep"]
    dims = d["ids"].shape
    at = np.full(dims, -1, dtype="i")
    at[np.arange(len(keep))[:, None], keep] = np.arange(keep.size).reshape(keep.shape)
    check(int((at >= 0).sum()) == keep.size and v.shape == (z["ptr"][-1], len(KINDS), len(LABELS)))
    for k in ("lo", "hi"):
        check(np.array_equal(z[k], np.take_along_axis(d[k], keep, axis=1).ravel()))
    check(
        np.array_equal(z["reference"], np.take_along_axis(d["reply_modern"], keep, axis=1).ravel())
    )
    return at


def regional(z, d, v, slot, mode, baseline=None):
    if mode not in MODES:
        raise ValueError(mode)
    old = feature_rows(d) if baseline is None else baseline
    start = z["ptr"][:-1]
    length = np.diff(z["ptr"])
    j = slot.clip(min=0)
    good = slot >= 0
    score = z["score"][j]
    out = {"az_seen": good}

    def add(name, value, relative=False):
        y = np.where(good, value, 0.0)
        out["az_" + name] = y
        if relative:
            mx = np.where(good, value, -np.inf).max(axis=1, keepdims=True)
            out["az_delta_" + name] = np.where(good, mx - y, 0.0)

    add("recheck", score, True)
    h = v[:, KINDS.index(mode)].astype("d")
    means = np.add.reduceat(h, start, axis=0) / length[:, None]
    std = np.sqrt(
        np.maximum(0, np.add.reduceat(h * h, start, axis=0) / length[:, None] - means * means)
    )
    peak = np.maximum.reduceat(h, start, axis=0)
    low = np.minimum.reduceat(h, start, axis=0)
    p = np.repeat(np.arange(len(length)), length)
    maxima = np.minimum.reduceat(
        np.where(h == peak[p], np.arange(len(p))[:, None], len(p)), start, axis=0
    )
    address = maxima - start[:, None] + z["lo"][:, None]
    check((address >= z["lo"][:, None]).all() and (address < z["hi"][:, None]).all())
    u, w = d["coords"][:, :, :2].transpose(2, 0, 1)
    first = start[j] + np.minimum(length[j] - 1, np.maximum(0, u - z["lo"][j]))
    last = start[j] + np.minimum(length[j] - 1, np.maximum(0, w - 1 - z["lo"][j]))
    check(np.all((first[good] >= start[j][good]) & (last[good] < z["ptr"][j + 1][good])))
    for t, name in enumerate(LABELS):
        loc = address[j, t]
        add(name + "_mean", means[j, t], True)
        add(name + "_std", std[j, t], True)
        add(name + "_max", peak[j, t], True)
        add(name + "_min", low[j, t])
        add(name + "_peak", peak[j, t] - means[j, t], True)
        add(name + "_edge", np.minimum(loc - d["left"], d["right"] - 1 - loc))
        add(name + "_delta", np.abs(loc - 0.5 * (u + w - 1)))
        add(name + "_begin", h[first, t])
        add(name + "_end", h[last, t])
        add(name + "_starts_agree", np.minimum(loc - u, w - 1 - loc))
    add("estimate", address[j, 2] - address[j, 1])
    add("peak_agreement", np.abs(address[j, 3] - address[j, 0]))
    new = np.stack(list(out.values()), axis=-1).astype("f")
    check(np.isfinite(new).all())
    return replace(old, names=old.names + tuple(out), x=np.concatenate([old.x, new], axis=-1))


def base_features(clauses, guard, questions, rows):
    """No hidden labels. Inputs are grammatical boundaries and the visible question."""
    a, b = clauses.spans.T
    st, ed = guard.sentence[a], guard.sentence[b - 1]
    left, right = guard.bounds[st], guard.bounds[ed + 1]
    cue = np.r_[0, np.cumsum(guard.cue)]
    blocked = np.r_[0, np.cumsum(guard.blocked)]
    q = rows[clauses.groups]
    stem = [s.lower().split()[0].strip(".,!?\"'") for s in questions]
    size = np.array([len(s.split()) for s in questions])
    features = dict(
        sentence_entrance=(a == left),
        sentence_exit=(b == right),
        from_start=a - left,
        before_end=right - b,
        sentence_size=right - left,
        sentence_number=ed - st + 1,
        negative_markers=cue[b] - cue[a],
        guarded_sentences=blocked[ed + 1] - blocked[st],
        pay_before=a - guard.left[a],
        pay_after=guard.right[b] - b,
        qsize=size[q],
        ratio=(b - a) / size[q],
    )
    for k in ("who", "what", "how", "why", "when", "where"):
        features["ask_" + k] = (np.asarray(stem) == k)[q]
    return features


def span_features(clauses, rows, cols, slot, z, v, mode, base):
    """Evaluate every candidate interval by prefix integration in its local word region."""
    if mode not in MODES:
        raise ValueError(mode)
    groups = clauses.groups
    slot_key = slot[rows, cols]
    valid = slot_key[groups] >= 0
    ptr = z["ptr"]
    a, b = clauses.spans.T
    w = (b - a).astype("d")
    key = np.maximum(0, slot_key)[groups]
    start, stop = ptr[key], ptr[key + 1]
    lo = z["lo"][key]
    left = np.clip(a - lo + start, start, stop)
    right = np.clip(b - lo + start, start, stop)
    n = right - left
    check((n[valid] > 0).all())
    out = dict(base)
    out["probe"] = valid
    out["coverage"] = np.where(valid, n / w, 0.0)
    out["unobserved"] = np.where(valid, w - n, 0.0)
    obs = v[:, KINDS.index(mode)].astype("d")
    prefix = np.vstack([np.zeros((1, obs.shape[1])), obs.cumsum(0)])

    def avg(u, t):
        return (prefix[t] - prefix[u]) / np.maximum(1, t - u)[:, None]

    left_edge = np.minimum(left, stop - 1)
    r = np.maximum(right - 1, start)
    inside = avg(left, right)
    before = avg(np.maximum(left - 7, start), left)
    after = avg(right, np.minimum(right + 7, stop))
    plus = avg(np.maximum(left - 2, start), np.minimum(left + 3, stop))
    minus = avg(np.maximum(right - 3, start), np.minimum(right + 2, stop))
    best = np.maximum.reduceat(obs, ptr[:-1], axis=0)
    p = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    peak = np.minimum.reduceat(
        np.where(obs == best[p], np.arange(len(p))[:, None], len(p)), ptr[:-1], axis=0
    )
    offsets = peak[key]

    def add(name, value):
        out["word_" + name] = np.where(valid, value, 0.0)

    for j, k in enumerate(LABELS):
        add(k + "_inside", inside[:, j])
        add(k + "_mass", inside[:, j] * np.sqrt(n))
        add(k + "_jump", inside[:, j] - 0.5 * (before[:, j] + after[:, j]))
        add(k + "_entrance", obs[left_edge, j])
        add(k + "_exit", obs[r, j])
        add(k + "_peak", ((offsets[:, j] >= left) & (offsets[:, j] < right)))
        add(k + "_lead", np.minimum(offsets[:, j] - left, right - 1 - offsets[:, j]))
    add("opening", plus[:, 1])
    add("ending", minus[:, 2])
    add("joint", plus[:, 1] + minus[:, 2])
    add("left_jump", plus[:, 0] - before[:, 0])
    add("right_jump", minus[:, 0] - after[:, 0])
    add("start_distance", np.abs(left_edge - offsets[:, 1]))
    add("end_distance", np.abs(r - offsets[:, 2]))
    add("span_distance", np.abs(left_edge - offsets[:, 1]) + np.abs(r - offsets[:, 2]))
    c = np.vstack([np.zeros((1, 2)), np.maximum(obs[:, [0, 3]], 0.0).cumsum(0)])
    for k, label in enumerate(("total", "local")):
        add(label + "_positive", c[right, k] - c[left, k])
        add(label + "_fraction", (c[right, k] - c[left, k]) / (c[stop, k] - c[start, k] + 1e-4))
    x = np.column_stack([clauses.x, *out.values()]).astype("f")
    check(np.isfinite(x).all())
    return replace(clauses, x=x, names=clauses.names + tuple(out))


def teach(clauses, actual, kernel):
    require = actual[clauses.groups]
    error = np.abs(clauses.spans - require).sum(1)
    if kernel == "near":
        z = -error / 3.0
    elif kernel == "exact":
        a, b = clauses.spans.T
        u, w = require.T
        miss = np.maximum(a - u, 0) + np.maximum(w - b, 0)
        z = -error / 1.5 - miss / 2.0
    else:
        raise ValueError(kernel)
    prob = clauses.probability(z)
    keep = clauses.sizes > 1
    mask = keep[clauses.groups]
    return Examples(clauses.x[mask], clauses.names, prob[mask], clauses.sizes[keep]).audit()
