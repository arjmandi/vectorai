"""Choose nested chapter views by the remaining ambiguity with each alternative."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .landmarks import learned, terms

CAPS = (64, 144, 256)
PRIMARY = "portrait"
METHODS = (
    PRIMARY,
    "initial",
    "distance",
    "average",
    "gap",
    "gap_cover",
    "bm",
    "bm_cover",
    "shuffled",
    "repeat",
    "linear",
    "unit",
    "restart",
)


def ensure(x):
    if not x:
        raise ValueError("Check chapter views, probabilities or coverage")


def affinity(p, q):
    p, q = np.broadcast_arrays(np.asarray(p, float), np.asarray(q, float))
    ensure(((p >= 0) & (p <= 1) & (q >= 0) & (q <= 1)).all())
    b = np.sqrt(p * q) + np.sqrt((1 - p) * (1 - q))
    return np.where(p > q, np.minimum(1.0, b), 1.0)


def rival_table(d, pred):
    # The average over focal postings of p_i + (K-1) q_i estimates
    # a book-wide sum. Subtract the observed chapters' probabilities.
    n = len(d.length)
    p, q = np.clip(np.asarray(pred, float), 0.001, 0.999).T
    k = d.keys
    counts = np.bincount(k)
    total = np.bincount(k, weights=p + (n - 1) * q) / counts
    missing = (total - np.bincount(k, weights=p)) / np.maximum(1, n - counts)
    table = np.repeat(np.clip(missing, 0.001, 0.999)[:, None], n, axis=1)
    table[k, d.doc] = p
    ensure(n > 1 and table.shape == (len(d.index), n) and np.isfinite(table).all())
    return table


def presence(d, text, indices):
    # Binary within sentence. The same term in a later sentence creates a second opportunity.
    mapping = {int(d.keys[i]): j for j, i in enumerate(indices)}
    key = []
    ptr = [0]
    for line in text:
        row = sorted({mapping[d.index[x]] for x in terms(line)})
        key.extend(row)
        ptr.append(len(key))
    out = csr_matrix((np.ones(len(key)), key, ptr), shape=(len(text), len(indices)))
    ensure((np.asarray(out.sum(0)).ravel() > 0).all())
    return out


@dataclass(frozen=True)
class Chapter:
    mention: csr_matrix
    size: np.ndarray
    pair: np.ndarray
    average: np.ndarray
    gap: np.ndarray
    bm: np.ndarray
    scrambled: np.ndarray

    @classmethod
    def from_text(cls, d, table, pred, j, units, size, seed):
        ix = np.arange(d.ptr[j], d.ptr[j + 1])
        words = presence(d, units, ix)
        keys = d.keys[ix]
        rival = np.delete(table[keys], j, axis=1)
        p, q = np.clip(np.asarray(pred[ix], float), 0.001, 0.999).T
        ensure(np.array_equal(p, table[keys, j]))
        active = (d.features[ix, 16] < 1).astype(float)
        pair = -np.log(affinity(p[:, None], rival)) * active[:, None]
        average = -np.log(affinity(p, q))[:, None] * active[:, None]
        gap = np.maximum(learned(pred[ix])[0], 0)[:, None] * active[:, None]
        bm = d.bm[ix, None] * active[:, None]
        shuffled = np.random.default_rng(seed).permuted(pair, axis=1)
        return cls(words, size, pair, average, gap, bm, shuffled).check()

    def check(self):
        n, v = self.mention.shape
        ensure(
            n > 0
            and self.size.shape == (n,)
            and self.size.dtype.kind in "iu"
            and (self.size > 0).all()
        )
        ensure((self.mention.data == 1).all() and self.mention.has_canonical_format)
        ensure(self.pair.shape == self.scrambled.shape and self.pair.shape[1] >= 1)
        ensure(
            all(
                x.ndim == 2 and len(x) == v and np.isfinite(x).all() and (x >= 0).all()
                for x in (self.pair, self.average, self.gap, self.bm, self.scrambled)
            )
        )
        return self

    def rates(self, method):
        ensure(method in METHODS)
        return {
            "average": self.average,
            "gap": self.gap,
            "gap_cover": self.gap,
            "bm": self.bm,
            "bm_cover": self.bm,
            "shuffled": self.scrambled,
        }.get(method, self.pair)

    def effective(self, keep, repeat=0.0):
        if not keep:
            return np.zeros(len(self.pair))
        counts = np.asarray(self.mention[list(keep)].sum(axis=0)).ravel()
        return (1 - np.power(repeat, counts)) / (1 - repeat)

    def direct(self, keep, repeat=0.0):
        # Re-evaluate the retained set through a product over terms.
        weight = self.effective(keep, repeat)
        use = weight > 0
        return np.prod(np.exp(-self.pair[use]) ** weight[use, None], axis=0)

    def path(self, method, caps=CAPS):
        ensure(
            all(isinstance(x, int) and x > 0 for x in caps)
            and list(caps) == sorted(set(caps))
            and caps
        )
        raw = self.rates(method)
        additive = method in ("gap", "gap_cover", "bm", "bm_cover", "distance")
        frozen = method in ("gap", "bm", "initial")
        repeat = 0.35 if method == "repeat" else 0.0
        power = 1.0 if method == "linear" else 0.0 if method == "unit" else 0.75
        cost = (4.0 + self.size) ** power
        keep = []
        available = np.ones(len(self.size), bool)
        scale = np.ones(len(raw))
        overlap = np.ones(raw.shape[1])
        spent = 0
        for cap in caps:
            if method == "restart":
                keep.clear()
                available.fill(True)
                scale.fill(1.0)
                overlap.fill(1.0)
                spent = 0
            while True:
                cand = np.flatnonzero(available & (self.size <= cap - spent))
                if not len(cand):
                    break
                values = self.mention[cand] @ (raw if frozen else raw * scale[:, None])
                if additive:
                    gain = values.mean(1)
                else:
                    gain = (-np.expm1(-values) * (1.0 if frozen else overlap)).mean(1)
                pos = int(np.argmax(gain / cost[cand]))
                best = int(cand[pos])
                keep.append(best)
                spent += int(self.size[best])
                available[best] = False
                if not additive and not frozen:
                    overlap *= np.exp(-values[pos])
                start, end = self.mention.indptr[best : best + 2]
                scale[self.mention.indices[start:end]] *= repeat
            ordered = sorted(keep)
            direct = self.direct(keep, repeat)
            audit = (
                float(np.max(abs(direct - overlap)))
                if method in (PRIMARY, "repeat", "linear", "unit", "restart")
                else 0.0
            )
            ensure(audit < 2.0e-12 and spent == self.size[ordered].sum() and spent <= cap)
            yield (
                ordered,
                dict(
                    words=spent,
                    units=len(ordered),
                    overlap=float(direct.mean()),
                    largest=float(direct.max()),
                    gap=audit,
                ),
            )
