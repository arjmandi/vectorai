"""Features available when three passages have already been displayed."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .native import extension
from .story_signals import STOP
from .subjects import TOKEN

B = 3
SIZE = 512
SEED = 71813
TYPES = ("local", "pairs", "conditioned")
FLAGS = np.array([[(m >> j) & 1 for j in range(B)] for m in range(8)], "f")
PAIRS = tuple((h, k) for h in range(1, 5) for k in range(h + 1))


def lexical(docs, questions, ids):
    """IDF and capital frequencies are edition-only. Unknown query terms have no effect."""
    vocab, ptr, values, counts = {}, [0], [], []
    mentioned, total, caps = Counter(), Counter(), Counter()
    for doc in docs:
        row = Counter()
        for word in TOKEN.findall(doc):
            token = word.casefold()
            if len(token) < 2 or token in STOP:
                continue
            j = vocab.setdefault(token, len(vocab))
            row[j] += 1
            if word[0].isupper():
                caps[j] += 1
        mentioned.update(row.keys())
        total.update(row)
        values.extend(row.keys())
        counts.extend(row.values())
        ptr.append(len(values))
    for q in questions:
        row = Counter(vocab[v] for w in TOKEN.findall(q) if (v := w.casefold()) in vocab)
        values.extend(row.keys())
        counts.extend(row.values())
        ptr.append(len(values))
    df = np.array([mentioned[j] for j in range(len(vocab))])
    cap = np.array([caps[j] / total[j] for j in range(len(vocab))])
    feat = np.column_stack([np.minimum(12, np.log((len(docs) + 1) / (df + 1))), cap]).astype("f")
    if len(questions) != len(ids):
        raise ValueError("Check number of questions")
    return extension("rooted").overlap(
        np.ascontiguousarray(ids, "i"),
        np.array(ptr, "i"),
        np.array(values, "i"),
        np.array(counts, "i"),
        feat,
        len(docs),
    )


def cues(q):
    words = TOKEN.findall(q)
    core = [v for v in words if v.casefold() not in STOP and len(v) > 1]
    d = Counter(w.casefold() for w in words)
    return [
        len(words),
        len(q),
        len(core),
        len(d),
        sum(v[0].isupper() for v in core),
        len(set(w.casefold() for w in core)),
        q.count(","),
        q.count("?"),
        *[
            d[w]
            for w in "and or what why when while how whose which then later after they but that with the".split()
        ],
    ]


def session(qs, score, cost, respond):
    """A fixed-size sketch of one request and its support scores. No across-question feature."""
    n = len(qs)
    if (
        n == 0
        or score.shape != (n, SIZE)
        or score.shape != cost.shape
        or respond.shape != (n, SIZE, 4)
    ):
        raise ValueError("Incompatible panel")
    s = score[:, [0, 1, 2, 3, 7, 15, 31, 63, 127, 255, -1]]
    dist = np.exp(score - score[:, :1])
    prob = dist / dist.sum(1, keepdims=True)
    return np.column_stack(
        [
            np.array([cues(q) for q in qs]),
            s,
            s[:, :1] - s[:, 1:],
            score.mean(1),
            score.std(1),
            cost[:, :3],
            cost.mean(1),
            cost.std(1),
            (prob**2).sum(1),
            prob[:, :3].sum(1),
            dist.sum(1),
            respond[:, :3].reshape(n, -1),
            respond.max(1),
            respond.mean(1),
            respond.std(1),
        ]
    ).astype("f")


def patterns(bits):
    if bits.ndim != 2 or bits.dtype != bool or bits.shape[1] != B:
        raise ValueError("Expected three booleans per request")
    return bits.astype("i") @ np.array([1, 2, 4], "i")


@dataclass
class Samples:
    ask: np.ndarray
    logit: np.ndarray
    role: np.ndarray
    early: np.ndarray
    local: np.ndarray
    pairs: np.ndarray
    word: np.ndarray

    def features(self, kind, states=None):
        if kind == "local" and states is None:
            return self.local
        if kind == "pairs" and states is None:
            return np.column_stack([self.local, self.pairs])
        if kind != "conditioned" or states is None:
            raise ValueError("Check requested condition")
        v = np.asarray(states)
        if v.ndim == 0:
            v = np.full(len(self.ask), v)
        if v.shape != (len(self.ask),) or v.dtype.kind not in "ui" or np.any((v < 0) | (v >= 8)):
            raise ValueError("One mask per candidate")
        use = FLAGS[v]
        number = use.sum(1)
        joint = self.word[
            np.arange(len(v))[:, None],
            7 + (2 * np.maximum(v.astype(int) - 1, 0))[:, None] + np.arange(2),
        ].reshape(len(v), -1)
        joint[number == 0] = 0
        pool = np.einsum("ni,nij->nj", use, self.word[:, 1:7].reshape(len(use), 3, -1))
        best = (self.early * use[:, :, None]).max(1)
        gain = (self.role - best).clip(min=0)
        return np.column_stack(
            [
                self.local,
                self.pairs,
                use,
                number,
                (self.logit * use).sum(1),
                pool,
                joint,
                best,
                gain,
                gain.sum(1),
                gain.max(1),
            ]
        ).astype("f", copy=False)


def examples(synopsis, scores, cost, responses, ids, num, word, rows, cols):
    """Sparse training rows or every tail candidate. Columns are zero-based in the tail."""
    n, p = scores.shape
    if (
        p != SIZE
        or len(synopsis) != n
        or cost.shape != (n, p)
        or ids.shape != (n, p)
        or responses.shape != (n, p, 4)
        or rows.ndim != 1
        or cols.shape != rows.shape
        or word.shape != (n, p - B, 21, 10)
        or not len(rows)
        or np.any((cols < 0) | (cols >= p - B))
        or np.any((rows < 0) | (rows >= n))
        or num < p
    ):
        raise ValueError("Incompatible observation array")
    j = cols + B
    qry = synopsis[rows]
    s = scores[rows, j]
    lead = scores[rows, :3]
    role = responses[rows, j]
    early = responses[rows, :3]
    lexical = word[rows, cols]
    rank = ids[rows, j]
    gap = rank[:, None].astype(float) - ids[rows, :3]
    overlap = np.minimum(role[:, None, :], early)
    change = (role[:, None, :] - early).clip(min=0)
    local = np.column_stack(
        [
            s,
            j,
            rank / num,
            cost[rows, j],
            s - lead[:, 0],
            s - lead[:, 2],
            s - scores[rows, 31],
            role,
            role.min(1),
            role.max(1),
            role.mean(1),
            role.std(1),
            lexical[:, 0],
            qry[:, :9],
            qry[:, 25:29],
            qry[:, 45:47],
        ]
    ).astype("f")
    pairs = np.column_stack(
        [
            lead,
            cost[rows, :3],
            gap,
            np.abs(gap),
            np.abs(gap).min(1),
            np.abs(gap) / num,
            (early * role[:, None, :]).sum(2),
            overlap.sum(2),
            overlap.max(2),
            change.sum(2),
            change.max(2),
            early.reshape(len(j), -1),
            lexical[:, 1:7].reshape(len(j), -1),
            lexical[:, [11, 12, 15, 16, 17, 18, 19, 20]][:, :, [0, 2, 4, 7]].reshape(len(j), -1),
        ]
    ).astype("f")
    if not np.isfinite(local).all() or not np.isfinite(pairs).all():
        raise ValueError("Nonfinite features")
    return Samples(rows, lead.astype("f"), role, early, local, pairs, lexical)
