"""Source-only chapter dictionaries. Each posting points at an original term occurrence."""

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .corroborate import stem
from .story_signals import STOP

PATTERN = re.compile("[a-zA-Z0-9]+")
LIMITS = (16, 32, 64, 144, 256, 512, None)


def terms(s):
    return [stem(x.lower()) for x in PATTERN.findall(s) if len(x) > 1]


def entries(s, index):
    # Repeated keys retain the first occurrence and cumulative style features.
    counts = {}
    pos = 0
    for m in PATTERN.finditer(s):
        x = m.group()
        if len(x) < 2:
            continue
        key = stem(x.lower())
        k = index.setdefault(key, len(index))
        row = counts.get(k)
        if row is None:
            row = counts[k] = [k, m.start(), m.end(), 0, 0, 0, 0, pos, pos, 0, 0]
        if row[3]:
            row[9] += pos - row[8] <= 25
            row[10] += pos - row[8] <= 100
        row[3] += 1
        row[4] += x[0].isupper()
        row[5] += x.isupper()
        row[6] += x.lower() in STOP
        row[8] = pos
        pos += 1
    return list(counts.values()), pos


@dataclass
class Dictionary:
    index: dict
    ptr: np.ndarray
    keys: np.ndarray
    doc: np.ndarray
    start: np.ndarray
    end: np.ndarray
    features: np.ndarray
    bm: np.ndarray
    tfidf: np.ndarray
    inverse: np.ndarray
    count: np.ndarray
    length: np.ndarray

    @classmethod
    def build(cls, texts):
        if len(texts) < 2:
            raise ValueError("Need at least two chapters")
        data = []
        ptr = [0]
        index = {}
        length = []
        for s in texts:
            r, n = entries(s, index)
            data.extend(r)
            length.append(n)
            ptr.append(len(data))
        if not index:
            raise ValueError("Missing addressable terms")
        key, start, end, tf, upper, allcaps, stop, first, last, near, medium = np.array(data, int).T
        ptr = np.asarray(ptr)
        length = np.maximum(1, np.asarray(length))
        docs = len(texts)
        row = np.repeat(np.arange(docs), np.diff(ptr))
        n = length[row]
        df = np.bincount(key)
        total = np.bincount(key, tf)
        caps = np.bincount(key, upper)
        most = np.zeros(len(index))
        np.maximum.at(most, key, tf)
        q = tf / total[key]
        entropy = np.bincount(key, -q * np.log(q))
        vocab = list(index)
        width = np.array(list(map(len, vocab)))
        digit = np.array([t.isdigit() for t in vocab])
        idf = np.log((docs + 1) / (df + 0.5))
        bm = idf[key] * 2.2 * tf / (tf + 1.2 * (0.25 + 0.75 * n / length.mean()))
        tfidf = (1 + np.log(tf)) * (1 + np.log((1 + docs) / (1 + df[key])))
        features = np.column_stack(
            [
                tf,
                tf / n,
                df[key],
                df[key] / docs,
                q,
                total[key],
                total[key] / length.sum(),
                most[key],
                tf / most[key],
                entropy[key],
                n,
                np.full(len(n), length.mean()),
                np.full(len(n), docs),
                upper / tf,
                allcaps / tf,
                caps[key] / total[key],
                stop / tf,
                width[key],
                digit[key],
                first / n,
                last / n,
                (last - first) / n,
                near / tf,
                medium / tf,
                bm,
                tfidf,
            ]
        )
        return cls(
            index,
            ptr,
            key,
            row,
            start,
            end,
            np.ascontiguousarray(features, "f"),
            bm,
            tfidf,
            idf,
            tf,
            length,
        )

    def queries(self, texts):
        keys = []
        mass = []
        ptr = [0]
        for s in texts:
            values = Counter(self.index[x] for x in terms(s) if x in self.index)
            keys.extend(values.keys())
            mass.extend(values.values())
            ptr.append(len(keys))
        return csr_matrix((np.array(mass, float), keys, ptr), shape=(len(texts), len(self.index)))

    def records(self, value):
        if len(value) != len(self.keys):
            raise ValueError("Check number of postings")
        # Sparse canonicalization (including .power) can sort the underlying buffers in place.
        return csr_matrix(
            (value, self.keys, self.ptr), shape=(len(self.ptr) - 1, len(self.index)), copy=True
        )

    def learn(self, refs):
        # Expected occurrence conditional on origin vs one different chapter (equal chapters).
        q = self.queries([s for r in refs for s in r])
        q.data[:] = 1.0
        length = np.asarray([len(x) for x in refs])
        if len(length) != len(self.length) or (length < 1).any():
            raise ValueError("Missing chapter reference")
        origin = np.repeat(np.arange(len(refs)), length)
        count = csr_matrix(
            (1.0 / length[origin], (origin, np.arange(len(origin)))), shape=(len(refs), len(origin))
        )
        freq = count @ q
        positives = np.asarray(freq[self.doc, self.keys]).ravel()
        total = np.asarray(freq.sum(0)).ravel()[self.keys]
        other = (total - positives) / (len(refs) - 1)
        return np.column_stack([positives, other])

    def ranks(self, priority):
        # Rank 1 is the first admitted term in its own chapter.
        if np.shape(priority) != self.keys.shape or not np.isfinite(priority).all():
            raise ValueError("Expected a finite priority per term")
        order = np.lexsort((np.arange(len(priority)), -np.asarray(priority), self.doc))
        rank = np.empty_like(order)
        rank[order] = 1 + np.arange(len(priority)) - self.ptr[self.doc]
        return rank


def learned(prediction):
    v = np.clip(np.asarray(prediction), 0.001, 0.999)
    if v.ndim != 2 or v.shape[1] != 2 or not np.isfinite(v).all():
        raise ValueError("Invalid token forecasts")
    p, q = v.T
    gap = p - q
    logit = np.log(p / (1 - p)) - np.log(q / (1 - q))
    return gap, logit, np.maximum(0.0, logit), p


def score_columns(d, forecast):
    gap, logit, plus, p = learned(forecast)
    default = d.bm
    inverse = d.inverse[d.keys]
    gain = np.maximum(0.0, gap)
    return dict(
        bm=default,
        tfidf=d.tfidf,
        inverse=inverse,
        count=d.count.astype(float),
        learned=plus,
        signed=logit,
        difference=gain,
        weighted=default * np.sqrt(p),
        separation=default * gain,
        root=default * np.sqrt(gain),
        blend=0.5 * default + 0.5 * plus,
    )


def assignment(d, forecast, scheme):
    gap, _, _, p = learned(forecast)
    coefficient = score_columns(d, forecast)[scheme["score"]]
    rule = scheme["admit"]
    priority = dict(
        own=coefficient,
        first=-d.start,
        bm=d.bm,
        common=d.count,
        expected=p,
        margin=coefficient * gap,
        positive=coefficient * p,
        rarity=d.inverse[d.keys],
        contrast=gap,
    )[rule]
    return np.asarray(coefficient, float), d.ranks(priority)


def parameters(d, queries, mode):
    q = queries.copy()
    if mode == "binary":
        q.data[:] = 1.0
    elif mode == "cosine":
        df = np.bincount(d.keys)
        q.data = (1 + np.log(q.data)) * (1 + np.log((len(d.length) + 1) / (1 + df[q.indices])))
    elif mode == "log":
        q.data = 1 + np.log(q.data)
    elif mode != "term":
        raise ValueError(mode)
    return q


def evaluate(d, q, coefficient, rank, cap, cosine=False):
    a = coefficient if cap is None else coefficient * (rank <= cap)
    proto = d.records(a).T
    values = (q @ proto).toarray()
    if cosine:
        values /= np.sqrt(np.maximum(np.asarray(proto.power(2).sum(0)), 1.0e-20))
    return values


def certify(q, columns, tiers, levels):
    """Stop once the lead exceeds the worst remaining positive score from all query terms.

    No ties are broken early. Returns score rows at stop, stopping level and query-term hits.
    This implementation is for operation counting, not for latency.
    """
    if any(v < 0 for v in q.data) or any(v < 0 for v in columns.data):
        raise ValueError("The unsigned certificate requires nonnegative weights")
    if (
        q.shape[1] != columns.shape[1]
        or columns.shape[0] < 2
        or not np.array_equal(columns.indptr, tiers.indptr)
        or not np.array_equal(columns.indices, tiers.indices)
        or len(levels) < 1
        or levels[-1] is not None
        or any(x < 1 for x in levels[:-1])
        or sorted(set(levels[:-1])) != list(levels[:-1])
    ):
        raise ValueError("Check dimensions or budget schedule")
    a = columns.tocsr()
    r = tiers.data
    obs = np.zeros((q.shape[0], a.shape[0]))
    seen = np.zeros(q.shape[0], int)
    stage = np.full(q.shape[0], -1)
    lower = 0
    for k, upper in enumerate(levels):
        active = np.flatnonzero(stage < 0)
        if len(active) == 0:
            break
        remaining = (r > upper) if upper is not None else np.zeros(len(r), bool)
        group = (r > lower) & ~remaining
        band = a.copy()
        band.data[~group] = 0.0
        band.eliminate_zeros()
        hits = q[active]
        obs[active] += (hits @ band.T).toarray()
        seen[active] += (
            np.asarray(hits.sign() @ np.bincount(band.indices, minlength=a.shape[1]))
            .ravel()
            .astype(int)
        )
        if upper is None:
            stage[active] = k
        else:
            tail = np.zeros(a.shape[1])
            np.maximum.at(tail, a.indices[remaining], a.data[remaining])
            limit = hits @ tail
            ranked = np.partition(obs[active], -2, axis=1)[:, -2:]
            # Guard float64 evaluation on these bounded datasets. Not an interval package.
            done = ranked[:, 1] - ranked[:, 0] > limit + 1.0e-9 * (1.0 + limit + ranked[:, 1])
            stage[active[done]] = k
            lower = upper
    return obs, stage, seen
