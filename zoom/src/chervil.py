"""Reference-free candidate observations at released word addresses."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import chain

import numpy as np

from .caraway import TEST, TRAIN, records
from .caraway_features import addr, interests, pages, term
from .caraway_rank import LIMIT, located, observation
from .caraway_reader import BOUNDARY, captured
from .caraway_scope import restore
from .guten import check

KEEP = 6
LIST_SEP = frozenset((",", ";", "&", "and", "or", "/", "plus"))
BOOL = frozenset(
    "is are was were do did does can could will would should have has had must am".split()
)
NUMBER = re.compile(r"\d")
COST = 30
FAMILIES = ("direct", "field")
LONG = ("long", "inside", "yes", "no")
SHORT = ("exact", "contains")
BETA = (0.25, 0.5, 1.5)


@dataclass
class Page:
    shard: str
    j: int
    s: dict
    w: list
    ids: np.ndarray
    cs: np.ndarray
    a: np.ndarray
    b: np.ndarray
    bits: np.ndarray
    chosen: np.ndarray
    features: np.ndarray
    cuts: np.ndarray
    loc: np.ndarray
    info: dict

    @classmethod
    def make(cls, name, j, s, bits, d, ranks, reader):
        w, ids, cs, a, b = addr(s)
        lo, hi = d["ptr"][j : j + 2]
        check(hi - lo == len(cs) and len(w) == len(bits))
        proposed = ranks["selected"][j]
        use = proposed[proposed >= 0]
        check(len(set(use)) == len(use) and (use < len(cs)).all())
        start = j % BOUNDARY * LIMIT
        stop = start + len(use)
        v = reader["ptr"][start : stop + 1]
        x = reader["data"][start:stop]
        check(len(x) == len(use))
        valid = x[:, 2] > 0
        check((x[valid, 0] >= a[use[valid]]).all() and (x[valid, 1] <= b[use[valid]]).all())
        info = dict(
            data=x,
            ptr=v - v[0],
            null=reader["null"][start:stop],
            sizes=reader["sizes"][v[0] : v[-1]],
            score=reader["score"][v[0] : v[-1]],
        )
        return cls(
            name,
            j,
            s,
            w,
            ids,
            cs,
            a,
            b,
            bits,
            use,
            d["x"][lo + use],
            d["cuts"],
            ranks["pred"][lo + use],
            info,
        )


def stream(which):
    check(which in ("fit", "val", "eval"))
    split = TEST if which == "eval" else TRAIN
    pool = defaultdict(list)
    for r in records("read_" + split):
        pool[r["shard"]].append(r)
    for r, t, p, b in zip(
        records("source"), records("observations"), records("rank"), records("scope"), strict=True
    ):
        if r["split"] != split:
            continue
        name = r["shard"]
        check(name == t["shard"] == p["shard"] == b["shard"])
        d = observation(t)
        ranks = located(p)
        bits = restore(b)
        for j, (s, mode, _) in enumerate(pages(r)):
            if j % BOUNDARY == 0:
                row = pool[name][j // BOUNDARY]
                check(int(row["offset"]) == j)
                reader = captured(row)
            if mode == which:
                yield Page.make(name, j, s, bits[j], d, ranks, reader)


def original_spans(ids, unit):
    if not unit:
        return ()
    out = []
    prev = 0
    for a, b in unit:
        check(0 <= prev <= a < b <= len(ids))
        check((not a or ids[a - 1] != ids[a]) and (b == len(ids) or ids[b - 1] != ids[b]))
        out.append((int(ids[a]), int(ids[b - 1]) + 1))
        prev = b
    return tuple(out)


def endpoint_space(ids, start, sizes):
    """Enumerate intervals of at most 30 WordPieces, including invisible internal words."""
    n = len(sizes)
    ptr = np.cumsum(np.r_[0, sizes], dtype="i")
    legal = np.r_[True, np.diff(ids) != 0, True][start : start + n + 1]
    good = sizes > 0
    a = np.flatnonzero(good & legal[:-1])
    b = np.flatnonzero(good & legal[1:]) + 1
    cost = ptr[b][None] - ptr[a][:, None]
    ii, jj = np.where((cost > 0) & (cost <= COST))
    lo, hi = a[ii], b[jj]
    check((lo < hi).all())
    return lo, hi, cost[ii, jj]


def distribution(logit, beta=1.0):
    origin = logit.max()
    unscaled = np.exp((logit - origin) * beta)
    p = unscaled / unscaled.sum()
    return p, float(np.log(unscaled.sum()) + origin * beta)


def stats(v, best):
    if not len(v):
        return [-60.0] * 5
    return [v[best], v.max(), v.mean(), v.std(), np.count_nonzero(v >= v[best])]


def pieces(w, a, b):
    if b - a < 3:
        return ()
    out = []
    prev = a
    for i in range(a, b):
        if w[i].casefold() in LIST_SEP:
            if i > prev:
                out.append((prev, i))
            prev = i + 1
    if prev < b:
        out.append((prev, b))
    return tuple(out) if 2 <= len(out) <= 6 else ()


def pair(w, top):
    for j in range(len(top)):
        for t in range(j + 1, len(top)):
            u, v = sorted((top[j], top[t]))
            a, b = u
            c, d = v
            if 1 <= c - b <= 3 and all(w[k].casefold() in LIST_SEP for k in range(b, c)):
                return (u, v), j
    return (), -1


@dataclass
class Example:
    index: int
    part: tuple
    raw: float
    margin: float
    feature: list
    diff: list


def local(page, i):
    a, b, length, _, _, _ = page.info["data"][i]
    left, right = page.info["ptr"][i : i + 2]
    u = page.info["score"][left:right].astype("d")
    sizes = page.info["sizes"][left:right]
    null = page.info["null"][i].astype("d")
    check(len(sizes) == len(u) == b - a)
    lo, hi, cost = endpoint_space(page.ids, a, sizes)
    if len(lo) == 0:
        return [], [-60.0] * 26, [-60.0] * (len(BETA) * 4)
    score = u[lo, 0] + u[hi - 1, 1]
    order = np.argsort(-score, kind="stable")[:KEEP]
    best = order[0]
    z = np.r_[score, null.sum()]
    p, logz = distribution(z)
    mu = float(z @ p)
    delta = logz - mu
    margin = score - null.sum()
    field = []
    extra = []
    for beta in BETA:
        v, norm = distribution(z, beta)
        avg = v @ z
        var = v @ ((z - avg) ** 2)
        field.extend((v[-1], v[best], norm - beta * avg, var))
        extra.append((v, v * (z - avg)))
    direct = [
        a,
        b - a,
        length,
        len(score),
        *null,
        null.sum(),
        score[best],
        margin[best],
        logz,
        p[-1],
        p[best],
        p[order].sum(),
        mu,
        delta,
        score[best] - score[order[min(1, len(order) - 1)]],
    ]
    for j, bestidx in enumerate((lo[best], hi[best] - 1)):
        direct.extend(stats(u[:, j], bestidx))
    check(len(direct) == 26)
    top = [(int(a + lo[t]), int(a + hi[t])) for t in order]
    options = [((q,), j, 0) for j, q in enumerate(top)]
    for j, (x, y) in enumerate(top[:2]):
        joins = pieces(page.w, x, y)
        if joins and all(
            (not lft or page.ids[lft] != page.ids[lft - 1])
            and (end == len(page.ids) or page.ids[end - 1] != page.ids[end])
            for lft, end in joins
        ):
            options.append((joins, j, 1))
    other, pos = pair(page.w, top)
    if other and all(opt[0] != other for opt in options):
        options.append((other, pos, 2))
    predictions = []
    for unit, j, source in options:
        h = order[j]
        first = lo == lo[h]
        final = hi == hi[h]
        values = [
            j,
            source,
            len(unit),
            lo[h],
            b - a - hi[h],
            cost[h],
            p[h],
            score[h],
            margin[h],
            score[h] - score[best],
            u[lo[h], 0],
            u[hi[h] - 1, 1],
            p[:-1][first].sum(),
            p[:-1][final].sum(),
        ]
        change = list(
            chain.from_iterable(
                (v[h], d[h], v[:-1][first].sum(), v[:-1][final].sum()) for v, d in extra
            )
        )
        predictions.append(Example(i, unit, float(score[h]), float(margin[h]), values, change))
    return predictions, direct, field


def word_features(w, unit, content, allq):
    a = unit[0][0]
    b = unit[-1][1]
    words = [w[j] for i, k in unit for j in range(i, k)]
    cnt = len(words)
    seq = [term(t) for t in words]
    stems = list(chain.from_iterable(t[1] for t in seq))
    text = " ".join(words).casefold()
    raw = [t.casefold() for t in words]
    flags = np.asarray([t[2:] for t in seq], dtype="i")
    inside = sum(v in content for v in stems)
    base = [
        cnt,
        b - a,
        len(text),
        len(stems),
        inside,
        inside / max(1, len(stems)),
        sum(v in allq for v in stems),
        int(raw[0] in ("a", "an", "the")),
        int(raw[-1] in (".", ",", ";")),
        int(raw[0] in ("in", "on", "by", "at")),
        int(words[0][0].isupper()),
        int(words[-1][-1].isupper()),
        *flags.sum(0),
        *flags.mean(0),
    ]
    for at in (a - 1, b):
        prev = w[at].casefold() if 0 <= at < len(w) else ""
        base += [
            int(prev in ("a", "an", "the")),
            int(prev in LIST_SEP),
            int(prev in (".", "!", "?")),
            int(prev in ("in", "on", "by", "at", "from", "to")),
        ]
    return base, text


def contrasts(values):
    top = values.max(0)
    return np.column_stack(
        [values - top, values - values.mean(0), (values[None, :, :] > values[:, None, :]).sum(1)]
    )


@dataclass
class Features:
    longs: np.ndarray
    tokens: np.ndarray
    ends: tuple
    guesses: list


def assemble(page):
    n = len(page.chosen)
    if n == 0:
        return None
    basic = []
    ps = []
    slope = []
    q, _, terms, _ = interests(page.s)
    content = set(terms)
    full = set(chain.from_iterable(term(s)[1] for s in q))
    boolean = int(bool(q) and q[0] in BOOL)
    for i in range(n):
        predictions, read, diff = local(page, i)
        ps += predictions
        basic.append(read)
        slope.append(diff)
    base = np.array(basic, "d")
    std = page.loc[:, :2]
    loc = page.loc[:, 2:]
    pos = page.cuts[1]
    head = np.column_stack(
        [
            page.features[:, :pos],
            np.arange(n),
            np.full(n, boolean),
            std,
            contrasts(std),
            base,
            contrasts(base[:, [7, 8, 10, 11, 14, 15]]),
        ]
    )
    body = np.column_stack([page.features[:, pos:], loc, contrasts(loc), np.asarray(slope)])
    longs = np.column_stack([head, body]).astype("f")
    if len(ps) == 0:
        return Features(longs, np.empty((0, 0), "f"), (head.shape[1], 0), ps)
    direction = []
    changes = []
    labels = []
    for v in ps:
        value, text = word_features(page.w, v.part, content, full)
        direction.append(v.feature + value)
        labels.append(text)
        changes.append(v.diff)
    texts = Counter(labels)
    points = Counter(v.part for v in ps)
    source = np.array([v.index for v in ps])
    selected = np.array([v.part[0][0] for v in ps])
    stop = np.array([v.part[-1][1] for v in ps])
    # Agreement among independently scored passages and nested candidates.
    compatibility = (selected[:, None] >= page.a[page.chosen]) & (
        stop[:, None] <= page.b[page.chosen]
    )
    vox = np.array([[texts[t], points[v.part]] for t, v in zip(labels, ps, strict=True)])
    raw = np.array([[v.raw, v.margin, v.feature[6]] for v in ps])
    direct = np.column_stack(
        [
            head[source],
            direction,
            vox,
            contrasts(raw),
            compatibility.sum(1),
            compatibility @ std,
            (compatibility[:, :, None] * std).max(1),
        ]
    )
    augment = np.column_stack(
        [body[source], changes, compatibility @ loc, (compatibility[:, :, None] * loc).max(1)]
    )
    answers = np.column_stack([direct, augment]).astype("f")
    check(np.isfinite(answers).all() and np.isfinite(longs).all())
    return Features(longs, answers, (head.shape[1], direct.shape[1]), ps)
