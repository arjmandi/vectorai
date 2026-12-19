"""Independent and cumulative forecasts of the same complete evidence."""

import re
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from .azalea_words import KINDS
from .gardenia_flow import Intervals, solve
from .guten import check
from .guten_features import feature_rows

MODES = ("bare", "full")
HEADS = ("cdf", "point", "rank")
ESTIMATES = ("point", "rank", "direct", "signed", "clip", "flow", "joint")
TOKEN = re.compile(r"\w+")


@dataclass(frozen=True)
class Features:
    x: np.ndarray
    keys: tuple
    cut: int

    def choose(self, mode):
        check(mode in MODES)
        n = self.cut if mode == "bare" else len(self.keys)
        return self.x[:, :n], self.keys[:n]


def target(pairs, spans, occurrences):
    """Minimal positive cell intervals and all containing intervals on a down-set."""
    f = Intervals.make(pairs)
    lft, rgt = spans.T
    z = np.zeros(len(lft), bool)
    for a, b, _ in occurrences:
        z |= (lft <= a) & (b <= rgt)
    extra = np.r_[z, False]
    minimal = z & ~(extra[f.left] | extra[f.right])
    check(np.array_equal(f.cdf(minimal.astype("d")) > 0, z))
    check(minimal.sum() <= len(occurrences))
    return z.astype("d"), minimal.astype("d")


def top_features(pairs, values, passage):
    """Only logits queried in this very question. Missing neighbors never cross a break."""
    a, b = pairs.T
    length = b - a
    data = {}

    def relative(name, x):
        data[name] = x
        data[name + "_gap"] = x.max() - x
        data[name + "_rank"] = len(x) - np.searchsorted(np.sort(x), x, "right")

    relative("logit", values)
    for width in (1, 2, 3):
        part = values[length == width]
        data["gap_to_" + str(width)] = part.max() - values if len(part) else np.zeros_like(values)
    rank = Intervals.make(pairs)
    score = np.r_[values, values.min()]
    skip = np.r_[values, 0.0]
    for label, idx in (("l", rank.left), ("r", rank.right), ("both", rank.both)):
        data["sub_" + label] = score[idx]
        data["increment_" + label] = values - score[idx]
    strongest = np.maximum(score[rank.left], score[rank.right])
    data["best_sub"] = strongest
    relative("gain", values - strongest)
    mixed = values - skip[rank.left] - skip[rank.right] + skip[rank.both]
    data["mixed"] = mixed
    data["sigmoid_mixed"] = rank.inverse(expit(values))
    lookup = {tuple(x): j for j, x in enumerate(pairs.tolist())}

    def at(k, u, v):
        j = np.fromiter(
            (lookup.get(x, -1) for x in zip(u.tolist(), v.tolist(), strict=True)), dtype="i"
        )
        ok = (j >= 0) & (passage[j] == passage)
        s = np.where(ok, values[j], values.min())
        data["score_" + k] = s
        data["versus_" + k] = np.where(ok, values - s, 0.0)
        # Geometry does not depend on logits. This flag is confined to the full fit.
        data["available_" + k] = ok
        return s

    left = at("first", a, a + 1)
    r = at("last", b - 1, b)
    outer_l = at("before", a - 1, a)
    outer_r = at("after", b, b + 1)
    add_l = at("left", a - 1, b)
    add_r = at("right", a, b + 1)
    at("move_left", a - 1, b - 1)
    at("move_right", a + 1, b + 1)
    data["outer"] = np.maximum(outer_l, outer_r)
    data["edge_min"] = np.minimum(left, r)
    data["edge_extra"] = values - np.maximum(left, r)
    data["extension"] = np.maximum(add_l, add_r) - values
    data["edge_density"] = values / np.sqrt(length)
    return data


def nearby(x, y, passage, lo, hi, source):
    """Choose one same-passage region by its overlap, then distance, then nomination order."""
    x = x.astype("i8")
    y = y.astype("i8")
    overlap = np.minimum(y[:, None], hi) - np.maximum(x[:, None], lo)
    valid = source == passage[:, None]
    level = np.abs(x[:, None] + y[:, None] - (lo + hi))
    distance = level + np.max(level, initial=0) + 1
    key = np.where(valid, overlap * (distance.max() + 1) - level, -1.0e18)
    j = key.argmax(1)
    i = np.arange(len(j))
    hit = valid[i, j] & (overlap[i, j] > 0)
    return j, hit


def regional(data, root, z, v, slot, i, a, b, page):
    x, y = data["lo"][i], data["hi"][i]
    parent = data["parent"][i]
    j, covered = nearby(a, b, page, x, y, parent)
    check((page == parent[j]).all())
    f = dict(context=covered, priority=j, core_start=a - x[j], core_end=y[j] - b)
    for key in ("reply_margin", "reply_raw", "reply_modern", "reply_cross"):
        m = data[key][i]
        f[key] = m[j]
        f["distance_" + key] = m.max() - m[j]
        f["rank_" + key] = len(m) - np.searchsorted(np.sort(m), m[j], "right")
    for key in (
        "wide_dense",
        "wide_bm25",
        "wide_dual",
        "wide_fusion",
        "local_bm25",
        "local_dense",
        "local_mix",
        "local_rank",
        "whole",
        "gap_wide_rank",
        "peak_dist",
        "locus_dist",
        "margin",
        "signal0",
        "signal1",
        "top",
        "mass_inside",
        "width",
        "question_length",
        "word_error",
        "candidate",
        "has_first_parent",
        "distance_first",
    ):
        if key in root.names:
            f["old_" + key] = root.x[i, j, root.names.index(key)]
    u, t = root.edges[i].T
    f["anchor_lead"] = u[j] - a
    f["anchor_tail"] = b - t[j]
    f["anchor_margin"] = np.minimum(u[j] - a, b - t[j])
    f["anchor_half"] = np.minimum(root.anchor[i, j] - a, b - 1 - root.anchor[i, j])
    contains = (a[:, None] <= u) & (t <= b[:, None])
    f["included"] = contains.sum(1)
    f["overlap"] = ((a[:, None] < t) & (u < b[:, None])).sum(1)
    for key in ("reply_margin", "reply_modern", "reply_cross"):
        m = data[key][i]
        f["anchor_" + key] = np.where(contains, m, m.min()).max(axis=1) - m.max()

    keep = np.flatnonzero(slot[i] >= 0)
    q, on = nearby(a, b, page, x[keep], y[keep], parent[keep])
    k = slot[i, keep[q]]
    start = z["ptr"][k]
    limit = z["ptr"][k + 1]
    left = np.clip(a - x[keep[q]] + start, start, limit)
    right = np.clip(b - x[keep[q]] + start, start, limit)
    m = np.maximum(1, right - left)
    f["saw"] = on
    f["fraction"] = np.where(on, m / (b - a), 0.0)
    h = v[:, KINDS.index("joint")].astype("d")
    offset = z["ptr"][:-1]
    best = np.maximum.reduceat(h, offset, axis=0)
    prefix = np.vstack([np.zeros((1, 4)), np.cumsum(h, axis=0)])
    middle = (prefix[right] - prefix[left]) / m[:, None]
    before = (prefix[left] - prefix[np.maximum(start, left - 5)]) / np.maximum(
        1, np.minimum(5, left - start)
    )[:, None]
    after = (prefix[np.minimum(limit, right + 5)] - prefix[right]) / np.maximum(
        1, np.minimum(5, limit - right)
    )[:, None]
    for pos, name in enumerate(("inside", "opening", "end", "relative")):
        for tag, w in (
            ("mean", middle),
            ("lead", h[np.minimum(left, limit - 1)]),
            ("tail", h[np.maximum(start, right - 1)]),
            ("source", best[k]),
            ("excess", middle - 0.5 * (before + after)),
        ):
            f[name + "_" + tag] = np.where(on, w[:, pos], 0.0)
    f["both_edges"] = f["opening_lead"] + f["end_tail"]
    return f


def lexical(parts, question, a, b):
    terms = set(TOKEN.findall(question.lower()))
    size = max(1, len(terms))
    hits = np.array(
        [[len(x & terms), len({v for v in x & terms if len(v) > 4}), len(x)] for x in parts],
        dtype="i",
    )
    prefix = np.vstack([np.zeros((1, 3), "i"), hits.cumsum(0)])
    return prefix[b] - prefix[a], size


def describe(data, q):
    meta, d, z, v, slot, questions, shelf, guard = data
    root = feature_rows(d)
    terms = [set(TOKEN.findall(w.lower())) for page in shelf.chunks for w in page.split()]
    check(len(terms) == shelf.n)
    cues = np.r_[0, np.cumsum(guard.cue)]
    records = []
    keys = ()
    for i, question in enumerate(questions):
        sl = slice(*q["ptr"][i : i + 2])
        pairs = q["pairs"][sl]
        values = q["value"][sl].astype("d")
        a, b = q["intervals"][sl].T
        u, w = pairs.T
        edge = q["limits"]
        page = shelf.ptr.searchsorted(a, "right") - 1
        check((b <= shelf.ptr[page + 1]).all())
        st = guard.bounds[guard.sentence[a]]
        en = guard.bounds[guard.sentence[b - 1] + 1]
        f = dict(
            cells=w - u,
            words=b - a,
            lead=edge[u + 1] - a,
            tail=b - edge[w - 1],
            tokens=q["tokens"][sl],
            starts=a - st,
            ends=en - b,
            sentences=guard.sentence[b - 1] - guard.sentence[a] + 1,
            cues=cues[b] - cues[a],
            before=a - guard.left[a],
            after=guard.right[b] - b,
            closed=guard.right[b] - guard.left[a],
            page_length=shelf.ptr[page + 1] - shelf.ptr[page],
        )
        # Lexical totals per active cell keep the cost linear in words actually addressed.
        active = np.unique(np.r_[u, w - 1])
        ids = np.concatenate([np.arange(edge[lft], edge[lft + 1]) for lft in active])
        offsets = np.searchsorted(ids, np.column_stack([a, b]))
        check(np.all(np.diff(offsets, axis=1).ravel() == b - a))
        token, n = lexical([terms[j] for j in ids], question, *offsets.T)
        f.update(
            lexical=token[:, 0],
            rare=token[:, 1],
            parts=token[:, 2],
            recall=token[:, 0] / n,
            proportion=token[:, 0] / (b - a),
            query=np.full(len(a), n),
        )
        f.update(regional(d, root, z, v, slot, i, a, b, page))
        cut = len(f)
        f.update(top_features(pairs, values, page))
        f["unseen_gain"] = values - f["reply_modern"]
        x = np.column_stack(list(f.values())).astype("f")
        check(np.isfinite(x).all() and (not keys or tuple(f) == keys))
        keys = tuple(f)
        records.append(x)
    return Features(np.vstack(records), keys, cut)


def estimates(pairs, utility, point, logit):
    rank = softmax(logit) * min(1.0, point.sum())
    direct = 0.5 * (rank + point)
    spec = Intervals.make(pairs)
    inv = spec.inverse(utility)
    clip = np.maximum(0.0, inv)
    clip /= max(1.0, clip.sum())
    plain = solve(spec, utility, tol=1.0e-9)
    joint = solve(spec, utility, direct, 1.0, tol=1.0e-9)
    check(max(plain.gap, joint.gap) < 1.0e-8)
    d = dict(
        point=point, rank=rank, direct=direct, signed=inv, clip=clip, flow=plain.p, joint=joint.p
    )
    check(tuple(d) == ESTIMATES)
    return np.column_stack(list(d.values())), (plain, joint)
