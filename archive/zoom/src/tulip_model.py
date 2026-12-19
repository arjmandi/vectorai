"""Nested ablations on exactly the same measured regions and proposed quotations."""

from dataclasses import dataclass, replace

import numpy as np

from .petal import check
from .tulip_signal import SHAPES, curves, profile, wave

LEVELS = {"whole": 0, "raw16": 1, "raw8": 2, "slope16": 1, "slope8": 2, "pulse16": 1, "pulse8": 2}
METHODS = tuple(LEVELS)
REGIONS = METHODS[:5]
READOUTS = ("last", "mean4", "middle", "late")


def region(k):
    check(k in LEVELS)
    return k.replace("pulse", "slope")


def family(k):
    check(k in LEVELS)
    return k.removesuffix("16").removesuffix("8")


def signals(c):
    margin = c.signal
    return np.column_stack((margin[:, -1], margin[:, -4:].mean(1), margin[:, 13], margin[:, 20]))


def summarize(c):
    s = c.signal
    out = {}
    for i, tag in ((0, "empty"), (-1, "full")):
        for j in range(28):
            out[f"{tag}_{j}_yes"] = c.logits[i, j, 0]
            out[f"{tag}_{j}_no"] = c.logits[i, j, 1]
            out[f"{tag}_{j}_margin"] = s[i, j]
    return out


def describe_region(c, how="slope"):
    out = summarize(c)
    if how == "whole":
        return out
    s = c.signal
    t = c.axis
    diff = np.diff(s, axis=0)
    width = np.diff(t)
    position = (t - t[0]) / c.size
    out.update(samples=len(t), longest=int(width.max()), shortest=int(width.min()))
    for name, v in (
        ("mean", s.mean(0)),
        ("peak", s.max(0)),
        ("low", s.min(0)),
        ("variation", abs(diff).sum(0)),
        ("std", s.std(0)),
    ):
        for j, z in enumerate(v):
            out[f"{name}_{j}"] = z
    v = signals(c)
    for j, key in enumerate(READOUTS):
        a = v[:, j]
        out[key + "_where"] = position[a.argmax()]
        out[key + "_top_before_end"] = a[:-1].max()
        out[key + "_positive"] = (a > 0).mean()
        out[key + "_cross"] = np.count_nonzero(np.diff(a > 0))
        out[key + "_terminal"] = a[-1]
    if how == "raw":
        return out
    check(how == "slope")
    d = np.diff(v, axis=0)
    for j, key in enumerate(READOUTS):
        h = d[:, j]
        p = h / width
        rise = int(h.argmax())
        fall = int(h.argmin())
        out[key + "_net"] = h.sum()
        out[key + "_gain"] = h[rise]
        out[key + "_gain_at"] = position[rise + 1]
        out[key + "_loss"] = h[fall]
        out[key + "_loss_at"] = position[fall + 1]
        out[key + "_up"] = p.max()
        out[key + "_down"] = p.min()
        out[key + "_jump"] = np.dot(p, h)
        out[key + "_recover"] = v[-1, j] - v[fall + 1, j]
        out[key + "_prominent"] = h[rise] / max(1e-10, abs(h).sum())
        out[key + "_tail"] = v[-1, j] - v[rise + 1, j]
    return out


def regional_example(base, slot, readings, method):
    how = family(region(method))
    rows = [describe_region(c, how) for c in readings]
    check(len(rows) == (slot >= 0).sum() and base.x.shape[:2] == slot.shape)
    keys = tuple(rows[0])
    x = np.asarray([list(r.values()) for r in rows], "f")
    check(all(tuple(r) == keys for r in rows))
    seen = slot >= 0
    z = np.where(seen[..., None], x[slot.clip(min=0)], 0.0)
    subset = [
        j
        for j, k in enumerate(keys)
        if k.endswith("_margin")
        and k.startswith("full_")
        or k
        in (
            "last_mean",
            "last_terminal",
            "mean4_terminal",
            "last_gain",
            "last_up",
            "last_net",
            "peak_27",
            "mean_27",
            "variation_27",
        )
    ]
    chosen = z[:, :, subset]
    delta = np.where(
        seen[..., None],
        chosen - np.max(np.where(seen[..., None], chosen, -np.inf), axis=1, keepdims=True),
        0.0,
    )
    values = np.concatenate((base.x, seen[..., None].astype("f"), z, delta), axis=2)
    names = (
        *base.names,
        "prefix_measured",
        *("prefix_" + k for k in keys),
        *("prefix_relative_" + keys[j] for j in subset),
    )
    check(len(names) == len(set(names)) == values.shape[2] and np.isfinite(values).all())
    return replace(base, names=names, x=values)


def interval_summary(c, spans, how):
    """No new probes. Zero support outside the observed region."""
    check(how in ("whole", "raw", "slope", "pulse"))
    a, b = spans.T
    check(len(spans) > 0 and (a < b).all())
    t = c.axis
    left = np.clip(a, c.start, c.stop)
    right = np.clip(b, c.start, c.stop)
    size = right - left
    mid = 0.5 * (left + right)
    v = signals(c)
    table = {"observed": np.ones(len(a)), "coverage": size / (b - a), "missing": b - a - size}

    def add(key, x):
        check(x.shape == (len(a), len(READOUTS)))
        for j, label in enumerate(READOUTS):
            table[key + "_" + label] = x[:, j]

    add("complete", np.broadcast_to(v[-1], (len(a), v.shape[1])))
    if how == "whole":
        return table
    begin_index, r = np.searchsorted(t, left, "right") - 1, np.searchsorted(t, right, "left")
    table["start_slack"] = left - t[begin_index]
    table["end_slack"] = t[r] - right
    table["cells"] = r - begin_index
    add("before", v[begin_index])
    add("after", v[r])
    for key, at in (
        ("entrance", left),
        ("middle", mid),
        ("exit", right),
        ("preceding", left - 8),
        ("following", right + 8),
    ):
        add(key, c.evaluate(at, v))
    variation = np.vstack((np.zeros((1, v.shape[1])), np.cumsum(abs(np.diff(v, axis=0)), axis=0)))
    add("span_variation", c.evaluate(right, variation) - c.evaluate(left, variation))
    if how == "raw":
        return table
    d = np.diff(v, axis=0)
    length = np.diff(t)
    slopes = d / length[:, None]
    extent = np.maximum(
        0, np.minimum(right[:, None], t[None, 1:]) - np.maximum(left[:, None], t[None, :-1])
    )
    check(np.array_equal(extent.sum(1), size))
    pos = extent @ np.maximum(slopes, 0)
    neg = extent @ np.maximum(-slopes, 0)
    actual = c.evaluate(right, v) - c.evaluate(left, v)
    check(np.allclose(pos - neg, actual, atol=1e-9))
    add("positive", pos)
    add("negative", neg)
    add("net", actual)
    add("average_slope", actual / np.maximum(size, 1)[:, None])
    add("concentration", actual / np.sqrt(np.maximum(size, 1))[:, None])
    add("variation_share", (pos + neg) / (variation[-1] + 1e-6))
    add("energy", extent @ (slopes * slopes))
    add(
        "highest_gain",
        np.maximum(0, np.max(np.where(extent[:, :, None] > 0, slopes[None], 0), axis=1)),
    )
    add(
        "strongest_loss",
        np.minimum(0, np.min(np.where(extent[:, :, None] > 0, slopes[None], 0), axis=1)),
    )
    peak = d.argmax(0)
    add("contains_peak", extent[:, peak] / length[peak])
    add(
        "position",
        np.minimum(t[None, peak + 1] - left[:, None], right[:, None] - t[None, peak + 1]),
    )
    if how == "slope":
        return table
    for target in SHAPES:
        f = wave(t[None, :], a[:, None], b[:, None], target)
        for trend in (False, True) if target in ("integral", "echo") else (False,):
            k = target + ("_trend" if trend else "_level")
            x = profile(t, v, f, trend)
            table[k + "_energy"] = x.norm**2
            table[k + "_visible"] = x.norm > 0
            add(k + "_signed", x.change)
            add(k + "_agreement", x.agreement)
            add(k + "_improvement", x.reduction)
            add(k + "_response", np.arcsinh(x.slope))
    return table


def intervals(clauses, rows, cols, slot, readings, method):
    how = family(method)
    counts = clauses.sizes
    check(len(rows) == len(cols) == len(counts))
    lookup = slot[rows, cols]
    demo = interval_summary(readings[0], np.array([[readings[0].start, readings[0].stop]]), how)
    table = np.zeros((len(clauses.groups), len(demo)), "f")
    starts = np.r_[0, np.cumsum(counts)]
    for j in np.flatnonzero(lookup >= 0):
        s = slice(starts[j], starts[j + 1])
        check((clauses.groups[s] == j).all())
        current = interval_summary(readings[lookup[j]], clauses.spans[s], how)
        check(tuple(current) == tuple(demo))
        table[s] = np.column_stack(list(current.values()))
    names = clauses.names + tuple("prefix_" + k for k in demo)
    check(
        len(names) == len(set(names)) == len(demo) + len(clauses.names) and np.isfinite(table).all()
    )
    return replace(clauses, x=np.column_stack((clauses.x, table)), names=names)


@dataclass(frozen=True)
class Schedule:
    items: np.ndarray
    edges: np.ndarray
    values: np.ndarray

    def aligned(self, bank):
        observed = self.items[self.edges[:-1]]
        check(np.array_equal(bank["keep"].ravel(), observed[:, 2]))
        for tag, i in (("lo", 3), ("hi", 4)):
            check(np.array_equal(bank[tag], observed[:, i]))
        return self

    def expose(self, level):
        return curves(self.items, self.edges, self.values, level)
