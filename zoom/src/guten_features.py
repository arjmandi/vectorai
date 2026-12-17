"""Features available after a paid prefix of the 32 candidate neighborhoods."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .guten_rank import CANDIDATES

PREFIXES = (1, 2, 4, 8, 16, 32)
SOURCES = ("initial", "read", "all", "blind", "hidden")
BASIC = ("bm25", "dense", "bm25max", "densemax", "dual", "without")
CONTEXT = ("field", "alone", "fusion")


@dataclass(frozen=True)
class Features:
    names: tuple[str, ...]
    x: np.ndarray
    anchor: np.ndarray
    edges: np.ndarray
    parent: np.ndarray
    width: np.ndarray

    def roots(self):
        return self.anchor.shape


def prep(data, kind="all", count=CANDIDATES):
    """Do not load the remaining reader or reranker responses for restricted methods."""
    check(kind in SOURCES and count in PREFIXES and (kind == "read" or count == CANDIDATES))
    z = {
        k: v[:, :count]
        for k, v in data.items()
        if k
        in (
            "ids",
            "parent",
            "start",
            "stop",
            "left",
            "right",
            "lo",
            "hi",
            "peak",
            "locus",
        )
        or k.startswith(("local_", "wide_"))
    }
    if kind != "initial":
        for tag in ("reply_margin", "reply_raw"):
            z[tag] = data[tag][:, :count]
        if kind != "hidden":
            for tag in ("coords", "other", "starts"):
                z[tag] = data[tag][:, :count]
    if kind in ("all", "blind", "hidden"):
        for tag in ("reply_cross", "reply_modern"):
            z[tag] = data[tag][:, :count]
        z["full"] = data["full"]
        z["reply_whole"] = data["reply_whole"]
    return z


def feature_rows(data, kind="all", count=CANDIDATES):
    """One feature row depends only on the current query, candidate, and pre-read rankings.

    All cross-candidate joint decisions occur *after* producing individual scores.
    Blind ablates field observations from the score with the same shortlist and order.
    Hidden ablates predicted positions and uncertainty but keeps the neural margins.
    """
    t = prep(data, kind, count)
    n, k = t["ids"].shape
    check(n > 0 and k == count)
    lo, hi, left, right, start, stop = (
        t[key] for key in ("lo", "hi", "left", "right", "start", "stop")
    )
    check(((start <= lo) & (lo <= left) & (left < right) & (right <= hi) & (hi <= stop)).all())
    parent = t["parent"]
    width = stop - start
    h = (left + right - 1) / 2.0
    f = {}

    def add(key, a):
        check(key not in f)
        f[key] = np.broadcast_to(a, (n, k))

    def observe(key):
        a = t[key]
        add(key, a)
        add("gap_" + key, a[:, :1] - a)
        add(key + "_rank", t[key + "_rank"])

    # The first candidate is known before any calls and present for every prefix.
    for name in BASIC + (() if kind == "blind" else CONTEXT):
        observe("wide_" + name)
    for name in ("bm25", "dense") + (() if kind == "blind" else ("field", "alone", "mix", "rank")):
        observe("local_" + name)
    if kind != "blind":
        add("candidate", np.arange(k)[None])
        add("peak_left", t["peak"] - left)
        add("peak_right", right - 1 - t["peak"])
        add("peaks_apart", np.abs(t["peak"] - t["locus"]))
    add("length", width)
    add("core", right - left)
    add("lead", left - start)
    add("tail", stop - right)
    add("where", (h - start) / width)
    add("has_first_parent", parent == parent[:, :1])
    add("distance_first", np.abs(h - h[:, :1]))
    a, b = left, right
    if kind != "initial":
        add("raw", t["reply_raw"])
        add("margin", t["reply_margin"])
        if kind != "hidden":
            a, b, _, _, i, j, m, p = np.moveaxis(t["coords"], 2, 0)
            check(
                ((lo <= a) & (a < b) & (b <= hi) & (i >= 0) & (i < j) & (j <= m) & (m <= p)).all()
            )
            mid = (a + b - 1) * 0.5
            add("words", b - a)
            add("width", j - i)
            add("question_length", p - m)
            add("visible_tokens", m)
            add("inside", (mid >= left) & (mid < right))
            add("left", a - lo)
            add("right", hi - b)
            add("word_shift", mid - h)
            add("word_error", np.abs(mid - h))
            if kind != "blind":
                add("peak_off", mid - t["peak"])
                add("peak_dist", np.abs(mid - t["peak"]))
                add("locus_dist", np.abs(mid - t["locus"]))
            for i, z in enumerate(np.moveaxis(t["other"], 2, 0)):
                add(f"signal{i}", z)
            pos, stop_pos, amt = np.moveaxis(t["starts"], 3, 0)
            check(((amt >= 0) & (amt <= 1)).all())
            for key, boolean in (
                ("same", pos == a[..., None]),
                ("inside", (pos >= left[..., None]) & (pos < right[..., None])),
                ("near", np.abs((pos + stop_pos - 1) * 0.5 - mid[..., None]) <= 16),
            ):
                add("mass_" + key, (amt * boolean).sum(-1))
            add("sum", amt.sum(-1))
            add("top", amt[..., 0])
    if kind in ("all", "blind", "hidden"):
        for name in ("cross", "modern"):
            add(name, t["reply_" + name])
        match = parent[..., None] == t["full"][:, None]
        check((match.sum(-1) <= 1).all())
        add("present", match.any(-1))
        add("whole", (match * t["reply_whole"][:, None]).sum(-1))
    if kind in ("initial", "hidden"):
        a = t["peak"]
        b = a + 1
    x = np.ascontiguousarray(np.stack(list(f.values()), axis=-1), dtype="f")
    check(x.shape == (n, k, len(f)) and np.isfinite(x).all())
    return Features(tuple(f), x, (a + b - 1) * 0.5, np.stack((a, b), 2), parent, width)
