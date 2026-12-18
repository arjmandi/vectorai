"""Common unmarked observations for physical answers. No label sources are opened."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .caraway_features import interests, stem
from .caraway_scope import Scope
from .chervil import BOOL, word_features
from .guten import check
from .kapok import ARMS, MODES, SOURCES, unpack
from .kapok_response import hull
from .mulberry import Page
from .oregano_field import Law

PARENT = {
    0: "top",
    2: "relative",
    7: "length",
    12: "markup",
    13: "query",
    14: "terms",
    15: "title",
    16: "numeric",
    17: "negative",
    19: "what",
    20: "when",
    21: "where",
    23: "who",
    25: "why",
    27: "numbers",
    31: "negations",
    33: "caps",
    39: "coverage",
    43: "bm25",
    45: "unique",
    49: "literal",
    53: "literal_bm25",
    61: "spread",
    63: "near",
    65: "per_word",
}
LOC = ("lexical", "context", "transport")
SINGLE = SOURCES[len(ARMS) :]
WORD = (
    "words",
    "span",
    "letters",
    "stems",
    "content",
    "rate",
    "any",
    "article",
    "punctuation",
    "preposition",
    "upper",
    "capital",
    *(
        s + "_" + v
        for s in ("n", "frac")
        for v in ("number", "year", "negation", "cap", "end", "bracket")
    ),
    *(s + "_" + v for s in ("previous", "next") for v in ("article", "list", "end", "link")),
)


@dataclass
class Witness:
    index: np.ndarray
    win: np.ndarray
    at: np.ndarray
    left: np.ndarray
    last: np.ndarray
    rank: np.ndarray
    begins: np.ndarray
    ends: np.ndarray
    count: np.ndarray
    votes: np.ndarray

    @classmethod
    def make(cls, p, b):
        n = len(b.counts)
        info = p.info
        windows = info["data"][:, :2]
        a, z = windows.T
        first = b.words[:, 0, 0]
        end = b.words[np.arange(n), b.counts - 1, 1]
        support = unpack(b.support, len(a))
        check(np.array_equal(support, (a <= first[:, None]) & (z >= end[:, None])))
        i, j = np.nonzero(support)
        at = np.searchsorted(i, np.arange(n))
        check(n > 0 and len(j) >= n and np.array_equal(i[at], np.arange(n)))
        c = b.counts[i].astype("i")
        q, k = np.nonzero(np.arange(b.words.shape[1]) < c[:, None])
        left, last = b.words[i[q], k].T
        delta = info["ptr"][j[q]] - a[j[q]]
        u, v = left + delta, last + delta - 1
        check((info["sizes"][u] > 0).all() and (info["sizes"][v] > 0).all())
        seq = np.cumsum(c) - c
        ballots = (b.vote[i].astype("i") & (1 << j[:, None, None])) != 0
        check(np.array_equal(j[q][seq], j))
        return cls(i, j, at, u, v, q, seq, seq + c - 1, c, ballots)

    def peak(self, x):
        check(len(x) == len(self.index))
        return np.maximum.reduceat(x, self.at, axis=0)

    def mean(self, x):
        check(len(x) == len(self.index))
        n = np.diff(np.r_[self.at, len(x)])
        return np.add.reduceat(x, self.at, axis=0) / n.reshape((-1,) + (1,) * (x.ndim - 1))

    def components(self, x, method):
        check(len(x) == len(self.rank))
        return method.reduceat(x, self.begins, axis=0)


def singles(p, readers, w):
    check(len(readers) == len(MODES))
    raw = np.stack([r["score"] for r in readers], axis=1).astype("d")
    null = np.stack([r["null"] for r in readers], axis=1).astype("d")
    score = np.concatenate([raw, raw.mean(1, keepdims=True)], axis=1)
    outside = np.concatenate([null, null.mean(1, keepdims=True)], axis=1)
    i = w.win[w.rank]
    ls = score[w.left, :, 0] - outside[i, :, 0]
    r = score[w.last, :, 1] - outside[i, :, 1]
    each = ls + r
    first = ls[w.begins]
    last = r[w.ends]
    total = first + last
    mean = w.components(each, np.add) / w.count[:, None]
    low = w.components(each, np.minimum)
    top = np.full((len(null), len(SINGLE)), -np.inf)
    np.maximum.at(top, w.win, mean)
    votes = w.votes[:, 0, len(ARMS) :]
    check((mean[votes] == top[w.win][votes]).all() and (w.count[votes.any(1)] == 1).all())
    check((mean[w.votes[:, 1, len(ARMS) :]] <= top[w.win][w.votes[:, 1, len(ARMS) :]]).all())
    features = {}
    for name, val in (
        ("first", first),
        ("last", last),
        ("exterior", total),
        ("margin", mean),
        ("weakest", low),
        ("relative", mean - top[w.win]),
        ("outside", outside[w.win].sum(2)),
        ("raw", mean + outside[w.win].sum(2)),
    ):
        x = w.peak(val)
        for j, k in enumerate(SINGLE):
            features[k + "_" + name] = x[:, j]
    high = w.peak(mean)
    pooled = mean[:, :-1].mean(1)
    features.update(
        single_avg=w.mean(pooled),
        single_spread=high[:, :-1].std(1),
        single_low=high[:, :-1].min(1),
        single_top=high[:, :-1].max(1),
        single_change=w.peak(pooled) + w.peak(-pooled),
        single_diff=w.peak(np.abs(first[:, -1] - last[:, -1])),
        single_vs_page=w.peak(pooled) - pooled.max(),
    )
    return features


def multiple(page, rec, w, reader):
    law = Law.from_reader(page, rec)
    field = law.solve()
    law.check(field)
    info = rec.info
    valid = info["sizes"] > 0
    pos = np.cumsum(valid, dtype="i") - 1
    u, v = pos[w.left], pos[w.last]
    a = w.win[w.rank]
    check((u >= law.ptr[a]).all() and (v < law.ptr[a + 1]).all() and (u <= v).all())
    first = u[w.begins]
    last = v[w.ends]
    start = law.scores[first, 0]
    end = law.scores[last, 1]
    inner = law.scores[u, 2] * (u != first[w.rank]) + law.scores[v, 3] * (v != last[w.rank])
    bonus = w.components(inner, np.add)
    bias = law.bias[w.win, w.count]
    score = start + end + bonus + bias
    best = field.best[w.win, w.count]
    global_top = field.best[w.win, 1:].max(1)
    nominated = w.votes[:, 0, reader]
    check((score <= best).all() and (best[nominated] == score[nominated]).all())
    check(np.all(np.isfinite(score)) and (score <= global_top).all())
    raw = info["score"].astype("d")
    n = info["null"].astype("d")
    outer_raw = raw[w.left[w.begins], 0] + raw[w.last[w.ends], 1]
    null = n[w.win, 0] + n[w.win, 1]
    prob = field.prob[w.win, w.count]
    check((prob > 0).all())
    logp = score - field.logz[w.win]
    z = field.logz[w.win]
    endpoint = field.grad[first, 0] * field.grad[last, 1]
    return dict(
        first=w.peak(start),
        last=w.peak(end),
        margin=w.peak(score),
        best_count=w.peak(score - best),
        best_window=w.peak(score - global_top),
        appearance=w.peak(logp),
        relative=w.peak(logp) - logp.max(),
        mean=w.mean(score),
        raw=w.peak(outer_raw),
        uncut=w.peak(outer_raw - null),
        outside=w.peak(null),
        interior=w.peak(bonus),
        bias=w.peak(bias),
        signal=w.peak(z),
        any_list=w.peak(field.prob[w.win, 2:].sum(1)),
        count_prob=w.peak(prob),
        endpoints=w.peak(endpoint),
        conditional=w.peak(logp - np.log(prob)),
        best_page=w.peak(score) - score.max(),
    )


def context(p, b, w, g):
    a = b.words[:, 0, 0]
    z = b.words[np.arange(len(a)), b.counts - 1, 1]
    closed = hull(b, g)
    j = w.win
    left, right = p.info["data"][j, :2].T
    before = a[w.index] - left
    after = right - z[w.index]
    check((before >= 0).all() and (after >= 0).all() and np.array_equal(p.cuts, [66, 94, 130]))
    source = p.chosen[j]
    v = dict(
        rank=-w.peak(-j),
        parent_before=w.peak(a[w.index] - p.a[source]),
        parent_after=w.peak(p.b[source] - z[w.index]),
        window_before=w.peak(before),
        window_after=w.peak(after),
        window_size=w.peak(right - left),
        edge=w.peak(np.minimum(before, after)),
        earliest=a,
        fraction=a / max(1, len(p.w)),
        opening=a - g.bounds[g.sentence[a]],
        closing=g.bounds[g.sentence[z - 1] + 1] - z,
        sentences=g.sentence[z - 1] - g.sentence[a] + 1,
        closed=closed[:, 1] - closed[:, 0],
        close_before=a - closed[:, 0],
        close_after=closed[:, 1] - z,
        price=b.cost,
        parts=b.counts,
        wordpieces=w.peak(p.info["data"][j, 2]),
    )
    for i, k in PARENT.items():
        v["parent_" + k] = w.peak(p.features[j, i])
    for i, k in enumerate(LOC):
        x = p.loc[j, i]
        v["loc_" + k] = w.peak(x)
        v["loc_" + k + "_mean"] = w.mean(x)
        v["loc_" + k + "_relative"] = w.peak(x) - x.max()
    return v, closed


def lexical(p, b, g):
    q, _, terms, _ = interests(p.s)
    content = set(terms)
    full = set(map(stem, q))
    flags = []
    raw = []
    loose = []
    for i in range(len(b.counts)):
        unit = b.unit(i)
        vec, text = word_features(p.w, unit, content, full)
        flags.append(vec)
        raw.append(tuple(tuple(p.w[a:z]) for a, z in unit))
        loose.append(text)
    v = dict(zip(("word_" + k for k in WORD), np.array(flags).T, strict=True))
    for k, data in (("occurrences", raw), ("folded", loose)):
        freq = Counter(data)
        v[k] = np.asarray([freq[x] for x in data])
    n = len(flags)
    v["multiple"] = np.full(
        n,
        bool(
            {"are", "were", "have", "list", "names", "all", "both", "three", "two", "four"} & set(q)
        ),
    )
    v["yesno"] = np.full(n, bool(q and q[0] in BOOL))
    v["joins"] = np.full(n, bool({"and", "or", "between", "besides", "also"} & set(q)))
    check(len(g.sentence) == len(p.w))
    return v, loose


def votes(b):
    lead = b.vote[:, 0]
    all_ranks = lead | b.vote[:, 1]
    v = {}
    for src, mask in zip(SOURCES, lead.T, strict=True):
        v[src + "_votes"] = np.bitwise_count(mask)
    for src, mask in zip(SINGLE, b.vote[:, 1, len(ARMS) :].T, strict=True):
        v[src + "_seconds"] = np.bitwise_count(mask)
    v["readers"] = (all_ranks[:, :-1] > 0).sum(1)
    v["leaders"] = (lead[:, :-1] > 0).sum(1)
    v["sources"] = (lead > 0).sum(1)
    v["witnesses"] = np.bitwise_count(b.support)
    v["selected_windows"] = np.bitwise_count(np.bitwise_or.reduce(all_ranks, axis=1))
    v["mentions"] = np.bitwise_count(all_ranks[:, :-1]).sum(1)
    v["leading_mentions"] = np.bitwise_count(lead[:, :-1]).sum(1)
    v["nomination_share"] = v["leading_mentions"] / (6 * v["witnesses"])
    for k, x in (
        ("first", b.words[:, 0, 0]),
        ("last", b.words[np.arange(len(b.counts)), b.counts - 1, 1]),
    ):
        _, code, count = np.unique(x, return_inverse=True, return_counts=True)
        v[k + "_frequency"] = count[code]
        v[k + "_leading"] = np.bincount(code, v["leaders"])[code]
    return v


def summarize(v, loose):
    idx = {}
    group = np.array([idx.setdefault(k, len(idx)) for k in loose])
    for tag in (
        "average_margin",
        "structured_appearance",
        "direct_appearance",
        "loc_context",
        "leaders",
    ):
        x = v[tag].astype("d")
        high = np.full(len(idx), -np.inf)
        np.maximum.at(high, group, x)
        v[tag + "_text_gap"] = x - high[group]
        v[tag + "_text_mass"] = high[group] + np.log(
            np.bincount(group, weights=np.exp(x - high[group]))[group]
        )
    v["cross_margin"] = (v["structured_margin"] + v["direct_margin"] + 2 * v["average_margin"]) / 4
    v["cross_relative"] = v["cross_margin"] - v["cross_margin"].max()
    for k in ("cross_margin", "average_margin", "structured_margin"):
        x = v[k]
        lead = int(x.argmax())
        rival = np.partition(x, -2)[-2] if len(x) > 1 else x[0]
        v[k + "_rival"] = x - np.where(np.arange(len(x)) == lead, rival, x[lead])
    return v


def features(p, readers, roles, b):
    page = Page.from_reader(p)
    g = Scope.make(p.bits, "wide")
    w = Witness.make(p, b)
    v, closed = context(p, b, w, g)
    words, loose = lexical(p, b, g)
    v.update(words)
    v.update(votes(b))
    v.update(singles(p, readers, w))
    for i, r in enumerate(roles):
        v.update({ARMS[i] + "_" + k: t for k, t in multiple(page, r, w, i).items()})
    summarize(v, loose)
    data = np.column_stack(list(v.values())).astype("f")
    check(np.isfinite(data).all() and data.shape == (len(b.counts), len(v)))
    return tuple(v), data, closed
