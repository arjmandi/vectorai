"""Independent address and word checks on the frozen menu, no new fitting."""

from collections import Counter
from itertools import chain

import numpy as np

from .dill import MAX
from .dill_grade import reply
from .guten import check
from .marigold import COPIES
from .marigold_menu import FAMILIES, PLANS, expand, masks
from .marigold_select import SHAPE
from .tulip_grade import OUTSIDE, risk

FEATURES = (
    "f1",
    "novel",
    "hit",
    "em",
    "focus_hit",
    "focus_words",
    "focus_empty",
    "focus_omitted",
    "display_words",
    "display_empty",
    "display_omitted",
    "model_f1",
    "model_novel",
    "oracle_f1",
    "oracle_novel",
    "same",
    "kept",
    "screen_kept",
)
COVERAGE = (
    "words",
    "novel",
    "seen",
    "seen_novel",
    "share",
    "share_novel",
    "lost_extra",
    "lost_missing",
    "perfect",
    "perfect_novel",
    "missing_gold",
)


def copy_supply(source, r, j):
    counts = Counter()
    for a, b in zip(r["lo"][j], r["hi"][j], strict=True):
        counts.update(chain.from_iterable(source.words[a:b]))
    return counts


def coverage(available, q, ref):
    gold = Counter(ref)
    eligible = gold & available
    match = {k: min(v, COPIES) for k, v in eligible.items()}
    new = sum(n for k, n in gold.items() if k not in q)
    kept = sum(match.values())
    unseen = sum(v for k, v in match.items() if k not in q)
    return np.array(
        [
            len(ref),
            new,
            kept,
            unseen,
            kept / max(1, len(ref)),
            unseen / max(1, new),
            eligible.total() - kept,
            len(ref) - eligible.total(),
            int(kept == len(ref)),
            int(unseen == new > 0),
            int(new == 0),
        ]
    )


def flagged(shelf, g):
    words = [w for text in shelf.chunks for w in text.split()]
    return np.r_[0, np.cumsum(np.array([bool(OUTSIDE.search(w)) for w in words]) & ~g.cue)]


def measure(src, prefix, q, ref, spans, copy, a, b):
    v = list(chain.from_iterable(src.words[a:b]))
    n = b - a
    if n:
        check(src.guard.close(a, b) == (a, b))
    hit = int(any(a <= u < t <= b for u, t, _ in spans))
    raw = reply(v, q, ref, n, hit, False)
    clipped = sum(min(k, COPIES, copy[t]) for t, k in (Counter(v) & Counter(ref)).items())
    new = sum(min(k, COPIES, copy[t]) for t, k in (Counter(v) & Counter(ref)).items() if t not in q)
    om = risk(src.guard, prefix, [(a, b)])[3] if n else 0
    return (
        *raw[:4],
        n,
        int(n == 0),
        om,
        2 * clipped / max(1, len(v) + len(ref)),
        2 * new / max(1, raw[-1] + sum(t not in q for t in ref)),
    )


def trial(src, prefix, g, first, selection, loc, q, ref, spans, copy, ordered):
    view = list(chain.from_iterable(g.levels))
    ix = expand(first, selection).reshape(FAMILIES, PLANS, 3).astype("i")
    check(ix.min() >= 0 and (ix < g.widths).all() and loc.shape == (len(view), FAMILIES, 2))
    link = np.ones(ix.shape, bool)
    for h, e in enumerate(g.edges):
        link[:, :, h + 1] = e[ix[:, :, h], ix[:, :, h + 1]]
    check(link[:, ordered, :].all())
    # The retention check below always compares the first screen to the current one.
    a, _, c = g.levels
    origin = [{w for i, j in v for w in range(i, j)} for v in a]
    after = [{w for i, j in v for w in range(i, j)} for v in c]
    final = np.array([[z <= u for u in after] for z in origin], bool)
    link[:, :, 2] = final[ix[:, :, 0], ix[:, :, 2]]
    check(link[:, ordered, :].all())
    node = ix + np.r_[0, np.cumsum(g.widths)[:2]]
    # Literal focus validity by a second, direct source-coordinate audit.
    legal = np.zeros(loc.shape[:2], bool)
    fo = loc[:, :, 0]
    end = loc[:, :, 1]
    direct = []
    for j, d in enumerate(view):
        check(all(src.guard.close(u, v) == (u, v) for u, v in d))
        hit = any(u <= s < t <= v for u, v in d for s, t, _ in spans)
        cost = sum(v - u for u, v in d)
        direct.append((hit, cost, int(not cost), risk(src.guard, prefix, d)[3]))
        for u, v in d:
            legal[j] |= (fo[j] >= u) & (fo[j] < end[j]) & (end[j] <= v)
    check((legal | ((fo == 0) & (end == 0))).all() and (end - fo <= 48).all())
    block = np.asarray(direct, "i")
    div = len(src.words) + 1
    code = fo.astype("i8") * div + end
    ids, inv = np.unique(code.ravel(), return_inverse=True)
    stats = np.asarray(
        [measure(src, prefix, q, ref, spans, copy, *divmod(int(k), div)) for k in ids]
    )
    # Reuse the independent all-interval solver with one legal reference for an upper bound.
    from types import SimpleNamespace

    case = SimpleNamespace(graph=g)
    _, value = src.solve(case, q, [ref], np.ones((len(view), 1, 6)))
    oracle = value[:, [MAX - 2, MAX - 1]]
    data = stats[inv].reshape(len(view), FAMILIES, 9)
    check(
        (data[..., :2] <= oracle[:, None, :] + 1e-10).all()
        and (data[:, :, 3] <= block[:, None, 0]).all()
    )
    check((data[..., -2:] <= data[..., :2] + 1e-10).all())
    # Verify exact retention on a query's codes. Previously shown positions can
    # remain present even if an independent choice has abandoned other words.
    family = np.arange(FAMILIES)[:, None, None]
    focus = code[node, family]
    initial = focus[:, :, :1]
    same = (initial > 0) & (focus == initial)
    kept = link & (initial > 0)
    changed = np.where((~link) & (initial > 0))
    if len(changed[0]):
        origin_index = np.broadcast_to(initial, node.shape)[changed]
        kept[changed] = [
            any(u <= y // div < y % div <= v for u, v in view[z])
            for y, z in zip(origin_index, node[changed], strict=True)
        ]
    check((~same | kept).all())
    chosen = data[node, family]
    areas = block[node]
    best = oracle[node]
    result = np.concatenate(
        [
            chosen[..., :2],
            areas[..., :1],
            chosen[..., 2:7],
            areas[..., 1:],
            chosen[..., 7:],
            best,
            np.stack([same, kept, link], axis=-1),
        ],
        axis=-1,
    )
    check(result.shape == (FAMILIES, PLANS, 3, len(FEATURES)))
    return (
        result.reshape(*SHAPE, 3, len(FEATURES)),
        coverage(copy, q, ref),
        np.stack([v.max(0) for v in np.split(oracle, np.cumsum(g.widths)[:2])]),
    )


def verify(t):
    settings = t["names"].tolist()
    ordered, _ = masks(settings)
    books = t["books"]
    n = len(books) * 30
    s = t["sum"]
    v = t["bookscores"]
    check(s.shape == (*SHAPE, 3, len(FEATURES)) and v.shape == (len(books), *SHAPE, 3, 3))
    check(len(set(books)) == len(books) and len(books) in (16, 60))
    check(
        np.isfinite(s).all()
        and (s >= 0).all()
        and np.allclose(v.sum(0), s[..., :3], atol=1e-9, rtol=0.0)
    )
    check((v >= 0).all() and (v <= 30 + 1e-9).all() and (s[..., 4] <= s[..., 2]).all())
    check((s[..., 5] <= 48 * n).all() and (s[..., 8] <= n * np.array([48, 112, 224])).all())
    check((s[..., 11:13] <= s[..., :2] + 1e-8).all() and (s[..., :2] <= s[..., 13:15] + 1e-8).all())
    check((s[..., 13:15] <= t["upper"].sum(0) + 1e-8).all())
    check(
        (s[:, :, ordered, :, 17] == n).all()
        and (s[:, :, ordered, :, 16] + s[:, :, ordered, :1, 6] == n).all()
    )
    check((s[:, :, ordered, 1:, 2] >= s[:, :, ordered, :2, 2]).all())
    check((s[:, -1, :, :, 7] == 0).all())
    check(t["coverage"].shape == (len(books), len(COVERAGE)))
    check(tuple(t["fields"]) == FEATURES and tuple(t["counts"]) == COVERAGE)
