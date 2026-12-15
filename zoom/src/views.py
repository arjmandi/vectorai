"""One quality potential for each complete display and an exact nested path decoder."""

import re
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .data import OUT
from .overview import BUDGETS


def masks(sets):
    return [sum(1 << int(i) for i in s) for s in sets]


@dataclass
class Graph:
    # Each view is a sorted tuple of original source positions.
    vertices: list
    edges: list

    def choose(self, utilities, method="nested"):
        if len(utilities) != 3 or any(
            len(x) != len(u) or not np.isfinite(u).all()
            for x, u in zip(self.vertices, utilities, strict=True)
        ):
            raise ValueError("Invalid vertex weights")
        if method == "independent":
            return [int(np.argmax(u)) for u in utilities]
        values = [np.array(x, dtype="d") for x in utilities]
        if method == "nested":
            for j in (1, 0):
                for i, adj in enumerate(self.edges[j]):
                    values[j][i] += np.max(values[j + 1][adj])
        elif method != "greedy":
            raise ValueError(method)
        chosen = [int(np.argmax(values[0]))]
        for j in [1, 2]:
            ok = self.edges[j - 1][chosen[-1]]
            chosen.append(int(ok[np.argmax(values[j][ok])]))
        return chosen

    def read(self, indices):
        return [list(s[j]) for s, j in zip(self.vertices, indices, strict=True)]

    def flow(self, utilities, time):
        """Uniform initial path law. Compute exact vertex marginals without storing every path."""
        if not np.isfinite(time) or time < 0:
            raise ValueError("Invalid elapsed time")
        optimum = self.choose(utilities)
        backwards = [time * np.asarray(x, dtype="d") for x in utilities]
        for j in (1, 0):
            for i, adj in enumerate(self.edges[j]):
                backwards[j][i] += np.logaddexp.reduce(backwards[j + 1][adj])
        log_z = np.logaddexp.reduce(backwards[0])
        marginals = [np.exp(backwards[0] - log_z)]
        for j in (0, 1):
            target = np.zeros_like(backwards[j + 1])
            for mass, adj in zip(marginals[j], self.edges[j], strict=True):
                if mass:
                    suffix = backwards[j + 1][adj]
                    target[adj] += mass * np.exp(suffix - np.logaddexp.reduce(suffix))
            marginals.append(target)
        mean = sum(p @ u for p, u in zip(marginals, utilities, strict=True))
        best = sum(x[i] for i, x in zip(optimum, utilities, strict=True))
        return marginals, mean, np.exp(time * best - log_z)

    @property
    def paths(self):
        n = np.array([len(row) for row in self.edges[1]])
        return int(sum(n[e].sum() for e in self.edges[0]))


def connect(vertices):
    v = [list(dict.fromkeys(tuple(sorted(s)) for s in rows)) for rows in vertices]
    if (
        len(v) != 3
        or not all(v)
        or any(len(set(s)) != len(s) or (s and min(s) < 0) for r in v for s in r)
    ):
        raise ValueError("Need three levels of distinct nonnegative addresses")
    a, b, c = map(masks, v)
    # Construct every valid edge between generated displays. Disjoint paths can merge.
    edges = []
    for src, dst in [(a, b), (b, c)]:
        adj = [np.array([j for j, y in enumerate(dst) if x & y == x], int) for x in src]
        if min(map(len, adj)) < 1:
            raise ValueError("A display cannot be extended")
        edges.append(adj)
    return Graph(v, edges)


def fill(lens, prior, order, cap):
    out = set(prior)
    left = cap - sum(lens[j] for j in prior)
    if left < 0:
        raise ValueError("Prior exceeds word budget")
    for v in order:
        if left < 5:
            break
        i = int(v)
        if i not in out and lens[i] <= left:
            out.add(i)
            left -= lens[i]
    return tuple(sorted(out))


def order(scores):
    return np.argsort(-scores, kind="stable")


def priorities(model, f, level, power=0.75, div=0.2):
    # One trajectory per document can be reused across hundreds of possible histories.
    lens = f["lens"]
    cost = 0
    selected = []
    while cost <= BUDGETS[level]:
        ok = lens + cost <= BUDGETS[level]
        ok[selected] = False
        if not ok.any():
            break
        v = model.values(f, level, selected) * (lens + 5.0) ** 0.77 / lens**power
        if selected and div:
            v -= v.max() * div * f["sim"][:, selected].max(1)
        j = int(np.where(ok, v, -np.inf).argmax())
        selected.append(j)
        cost += lens[j]
    return selected


def make_graph(model, f):
    lens = f["lens"]
    first = f["first_joint"]
    vals = first * (lens[:, None] + 5.0) ** 0.77
    brief = first[:, 0]
    middle = vals[:, 1]
    end = vals[:, 2]
    greedy1 = priorities(model, f, 1, 0.65)
    greedy2 = priorities(model, f, 2, 0.75)
    # Two distinct structures. One is a sequence of recommendations. The other
    # follows article order near a high-scoring group of consecutive sentences.
    unit = middle / lens**0.76
    sums = np.r_[0.0, np.cumsum(middle)]
    words = np.r_[0, np.cumsum(lens)]
    idx = np.arange(len(lens))
    ends = np.searchsorted(words, words[:-1] + 112, side="right") - 1
    val = (sums[ends] - sums[idx]) / (words[ends] - words[idx] + 24.0) ** 0.7
    peak = int(val.argmax())
    block = np.r_[
        idx[peak : ends[peak]], idx[ends[peak] : ends[peak] + 2], idx[max(0, peak - 2) : peak]
    ]
    candidates = [
        *order(brief)[:5],
        *greedy1[:2],
        *order(unit)[:2],
        *order(end / lens**0.9)[:2],
        *order(brief / lens**0.4)[:2],
        *order(f["title"])[:1],
    ]
    anchors = [(int(i),) for i in dict.fromkeys(candidates) if lens[i] <= BUDGETS[0]]
    if not anchors:
        legal = np.flatnonzero(lens <= BUDGETS[0])
        anchors = [(int(legal[brief[legal].argmax()]),)] if len(legal) else [()]
    mid_orders = [
        (112, greedy1),
        (112, order(unit)),
        (112, order(middle / lens**0.38)),
        (112, order(middle / lens)),
        (112, block),
        (112, order(end / lens**0.75)),
        (90, greedy1),
    ]
    # Include independently generated medium and long views so the relaxed control
    # need not start with one of our preferred first sentences.
    second = list(
        dict.fromkeys(fill(lens, a, seq, cap) for a in [*anchors, ()] for cap, seq in mid_orders)
    )
    full_orders = [(v, greedy2) for v in [154, 188, 224]] + [
        (224, order(end / lens**0.7)),
        (184, order(end / lens**0.7)),
        (224, order(end / lens)),
        (224, order(end / lens**0.40)),
    ]
    last = list(
        dict.fromkeys(fill(lens, s, seq, cap) for s in [*second, ()] for cap, seq in full_orders)
    )
    return connect([anchors, second, last])


ALERT = re.compile(
    r"\b(not|without|only|except|unless|never|however|although|but|limited|assume|failure|under|restriction)\b",
    re.I,
)
MARK = re.compile(r"[•▪●]|(?:^|\s)\([i1234v]+\)|(?:^|\s)[1-5]\)")
ACTOR = re.compile(
    r"\b(?:our|we|propose|introduce|show|contributions?|provide|present|demonstrate|release|prove|evaluate|find|proposed|novel|achieves?)\b",
    re.I,
)
LEAD = re.compile(
    r"^(it|they|therefore|these|this|that|them|their|its|as a result|moreover|such|thus|consequently|he|she|then|also)\b",
    re.I,
)


def enrich(texts, f):
    # No target, venue, index in the dataset or number of annotated facts.
    signal = np.column_stack(
        [[float(bool(g.search(s))) for s in texts] for g in [ALERT, MARK, ACTOR, LEAD]]
    )
    f["markers"] = signal
    g = f["first_joint"]
    lens = f["lens"]
    one = f["mat"].copy()
    one.data[:] = 1.0
    word = f["word_x"]
    # Aggregate over original vocabulary positions. Count coverage once, even on repetitions.
    f["cover_features"] = np.column_stack(
        [
            np.ones(len(word)),
            1 - word[:, 8],
            (word[:, 9] > 0) * (1 - word[:, 8]),
            (word[:, 0] >= 4) * (1 - word[:, 8]),
            np.log1p(word[:, 0]) * (1 - word[:, 8]),
            f["salience"],
            word[:, 4],
        ]
    )
    f["binary"] = one
    f["signals"] = np.column_stack(
        [
            g,
            g * (lens[:, None] + 5.0) ** 0.77,
            g * (lens[:, None] + 5.0) ** 0.77 / lens[:, None],
            f["title"],
            f["lex"] * len(g),
            lens,
            signal,
            f["struct"][:, :6],
            f["sent_x"][:, [5, 12, 13, 28, 29, 30, 31, 32, 33]],
            f["pred"],
        ]
    )
    return f


def summarize(f, states, level):
    n = len(f["lens"])
    num = len(states)
    lengths = np.array(list(map(len, states)))
    layer = np.repeat(np.arange(num), lengths)
    loc = np.fromiter((i for s in states for i in s), int, count=len(layer))
    x = sparse.csr_matrix((np.ones(len(loc)), (layer, loc)), shape=(num, n))
    total = x @ f["lens"]
    tokens = x @ f["sent_x"][:, 4]
    active = x @ f["binary"]
    binomial = active.copy()
    binomial.data[:] = 1.0
    new = binomial @ f["cover_features"]
    repeated = active @ f["cover_features"] - new
    # Relative source order, contiguous runs and missing neighbors of dependent clauses.
    positions = np.array(
        [
            [s[0], s[-1], len(s) - 1 - int(np.sum(np.diff(s) == 1)), max(np.diff(s), default=0)]
            if s
            else [0] * 4
            for s in states
        ]
    )
    xx = x.toarray().astype("f")
    gap = xx.copy()
    gap[:, 1:] *= 1.0 - xx[:, :-1]
    own = f["signals"]
    avg = (x @ own) / np.maximum(1.0, lengths[:, None])
    mx = np.full_like(avg, -np.inf)
    mn = np.full_like(avg, np.inf)
    np.maximum.at(mx, layer, own[loc])
    np.minimum.at(mn, layer, own[loc])
    mx[lengths == 0] = 0
    mn[lengths == 0] = 0
    val = own[:, [0, 4, 5]]
    top = order(own[:, [0, 7, 8][level]])
    cov = x[:, top[:8]].toarray()
    if n < 8:
        cov = np.pad(cov, ((0, 0), (0, 8 - n)))
    overlap = (x @ f["sim"] * xx).sum(1)
    pairs = (overlap - lengths) / np.maximum(1.0, lengths * (lengths - 1))
    # Approximate expected overlap per word is only an input. A complete-view model
    # can learn how saturation, order, repeated claims and shortened views affect it.
    v = x @ val
    guessed = [20.0, 108.0, 170.0][level]
    cue = np.column_stack(
        [
            lengths,
            total,
            tokens,
            tokens / np.maximum(total, 1),
            BUDGETS[level] - total,
            positions,
            positions[:, :2] / n,
            pairs,
            overlap,
            gap @ f["markers"],
            cov,
            (x @ np.arange(n)) / np.maximum(lengths, 1),
            gap @ val,
            v,
            v / (guessed + tokens[:, None]),
            new,
            repeated,
            new / np.maximum(1.0, tokens[:, None]),
            new / (guessed + tokens[:, None]),
            avg,
            mx,
            mn,
        ]
    )
    if level == 0:
        # Keep all direct sentence signals for the one-sentence level.
        cue = np.column_stack([cue, x @ f["sent_x"], x @ f["struct"]])
    if not np.isfinite(cue).all():
        raise ValueError("Invalid view features")
    return cue.astype("f")


class Potential:
    def __init__(self, ready=True):
        from catboost import CatBoostClassifier, CatBoostRegressor

        from .joint import Joint

        self.joint = Joint()
        self.sent = [CatBoostRegressor().load_model(str(OUT / f"sci-s{i}.cbm")) for i in range(3)]
        self.word = [CatBoostClassifier().load_model(str(OUT / f"sci-w{i}.cbm")) for i in range(3)]
        if ready:
            self.models = [
                CatBoostRegressor().load_model(str(OUT / f"view-{i}.cbm")) for i in range(3)
            ]

    def compile(self, texts, title):
        f = self.joint.prepare(texts, title)
        f["pred"] = np.column_stack([m.predict(f["sent_x"], thread_count=1) for m in self.sent])
        f["salience"] = np.column_stack(
            [m.predict_proba(f["word_x"], thread_count=1)[:, 1] for m in self.word]
        )
        graph = make_graph(self.joint, f)
        return graph, enrich(texts, f)

    def estimate(self, g, f):
        learned = []
        direct = []
        for i, states in enumerate(g.vertices):
            xx = summarize(f, states, i)
            pred = self.models[i].predict(xx, thread_count=1)
            vals = f["signals"][:, [0, 4, 5][i]]
            y = np.array(
                [
                    2
                    * sum(vals[list(s)])
                    / (sum(f["sent_x"][list(s), 4]) + [20.0, 108.0, 170.0][i])
                    if i
                    else sum(vals[list(s)])
                    for s in states
                ]
            )
            learned.append(pred)
            direct.append(y - y.mean())
        return learned, direct
