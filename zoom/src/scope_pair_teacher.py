"""Independent full attention and the hindsight isolation of a single edited passage."""

from dataclasses import dataclass

import numpy as np

from .scope_pair import TIMES, check


@dataclass(frozen=True)
class Layout:
    index: np.ndarray
    positions: np.ndarray
    order: np.ndarray
    n: int

    @classmethod
    def queries(cls, ptr):
        check((len(ptr) - 1) % 4 == 0 and ptr[0] == 0 and np.all(np.diff(ptr) > 0))
        n = (len(ptr) - 1) // 4
        i = np.arange(4 * n)
        order = np.r_[i[i % 4 == 0], i[i % 4 != 0]]
        sizes = np.diff(ptr)[order]
        pos = np.r_[0, np.cumsum(sizes)]
        index = np.arange(ptr[-1]) + np.repeat(ptr[order] - pos[:-1], sizes)
        check(np.array_equal(np.sort(index), np.arange(len(index))))
        return cls(index, pos, order, n)

    @property
    def plain(self):
        return int(self.positions[self.n])

    def prompts(self, array):
        check(array.shape[-1] == len(self.index))
        means = np.add.reduceat(array, self.positions[:-1], axis=-1) / np.diff(self.positions)
        out = np.empty_like(means)
        out[..., self.order] = means
        return out.reshape(*out.shape[:-1], self.n, 4)

    def totals(self, array):
        check(array.shape[-1] == self.plain)
        return np.add.reduceat(array, self.positions[: self.n], axis=-1)

    def owner(self, mapping):
        check(len(mapping) == self.n)
        return np.repeat(mapping[self.order // 4], np.diff(self.positions))


@dataclass(frozen=True)
class Raw:
    k: np.ndarray
    v: np.ndarray
    ptr: np.ndarray

    def __post_init__(self):
        check(self.v.shape == self.k.shape and self.ptr[0] == 0 and self.ptr[-1] == len(self.k))
        check(
            self.k.ndim == 2 and self.v.dtype == self.k.dtype == np.float64 and len(self.ptr) >= 3
        )
        check(
            (np.diff(self.ptr) > 0).all()
            and np.isfinite(self.v).all()
            and np.isfinite(self.k).all()
        )

    def __len__(self):
        return len(self.k)


@dataclass(frozen=True)
class Output:
    y: np.ndarray
    z: np.ndarray

    @classmethod
    def allocate(cls, parts, n, plain, d):
        return cls(
            np.empty((len(TIMES), parts, plain, d), "d"), np.empty((len(TIMES), parts, n), "d")
        )

    def verify(self):
        check(np.isfinite(self.y).all() and np.isfinite(self.z).all())
        return self


def batches(q, plain, block):
    check(
        q.ndim == 2
        and q.dtype == np.float64
        and np.isfinite(q).all()
        and 0 < plain <= len(q)
        and block >= 1
    )
    for begin, end in ((0, plain), (plain, len(q))):
        for i in range(begin, end, block):
            yield slice(i, min(i + block, end)), begin == 0


def blind(q, plain, docs, block=64):
    """No passage identity. Only the original two complete unmasked projections."""
    check(len(docs) == 2 and TIMES == (1, 2))
    ans = Output.allocate(2, len(q), plain, q.shape[1])
    for side, doc in enumerate(docs):
        for interval, values in batches(q, plain, block):
            w = q[interval] @ doc.k.T
            w *= 1.0 / np.sqrt(q.shape[1])
            peak = w.max(axis=1)
            w -= peak[:, None]
            np.exp(w, out=w)
            for i, t in enumerate(TIMES):
                if t == 2:
                    np.square(w, out=w)
                norm = w.sum(axis=1)
                ans.z[i, side, interval] = peak * t + np.log(norm) - np.log(len(doc))
                if values:
                    ans.y[i, side, interval] = (w @ doc.v) / norm[:, None]
            del w
    return ans.verify()


def separate(q, parts, doc, values):
    """Two summaries per row. No division by the mass of a subtracted passage."""
    starts = doc.ptr[parts]
    count = doc.ptr[parts + 1] - starts
    i, j = np.nonzero(np.arange(count.max())[None, :] < count[:, None])
    loc = starts[i] + j
    check((count > 0).all() and np.all(count < len(doc)))
    rest = q @ doc.k.T
    rest /= np.sqrt(q.shape[1])
    local = np.full((len(q), int(count.max())), -np.inf)
    local[i, j] = rest[i, loc]
    rest[i, loc] = -np.inf
    output = []
    for group, weights in enumerate((rest, local)):
        mx = weights.max(axis=1)
        weights -= mx[:, None]
        np.exp(weights, out=weights)
        z = []
        y = []
        for t in TIMES:
            if t == 2:
                weights *= weights
            norm = np.einsum("ij->i", weights)
            z.append(t * mx + np.log(norm))
            if values:
                if group == 0:
                    y.append((weights @ doc.v) / norm[:, None])
                else:
                    a = (weights[i, j] / norm[i])[:, None] * doc.v[loc]
                    y.append(np.add.reduceat(a, np.r_[0, np.cumsum(count[:-1])], axis=0))
        output.append((np.array(z), np.array(y), (len(doc) - count if group == 0 else count)))
    return output


def separated(q, plain, docs, owner, block=48):
    """First two channels repeat the original. Last two replace only one indicated passage."""
    check(
        len(docs) == 2
        and len(owner) == len(q)
        and (owner >= 0).all()
        and len(docs[0].ptr) == len(docs[1].ptr) > owner.max() + 1
    )
    result = Output.allocate(4, len(q), plain, q.shape[1])
    for where, values in batches(q, plain, block):
        a, b = [separate(q[where], owner[where], doc, values) for doc in docs]
        for j, (rest, inside) in enumerate(
            ((a[0], a[1]), (b[0], b[1]), (a[0], b[1]), (b[0], a[1]))
        ):
            u, v, n = rest
            x, y, k = inside
            mass = np.logaddexp(u, x)
            result.z[:, j, where] = mass - np.log(n + k)
            if values:
                result.y[:, j, where] = (
                    np.exp(u - mass)[:, :, None] * v + np.exp(x - mass)[:, :, None] * y
                )
    return result.verify()


def literal(q, parts, docs, known, plain, rows):
    """Replace the selected source rows before computing any query-key products."""
    ydiff = zdiff = 0.0
    for i in rows:
        a = parts[i]
        for j in (0, 1):
            keep = docs[j]
            swap = docs[1 - j]
            left, right = keep.ptr[a : a + 2]
            take = slice(*swap.ptr[a : a + 2])

            def join(u, v, left=left, right=right, take=take):
                return np.concatenate((u[:left], v[take], u[right:]))

            k = join(keep.k, swap.k)
            if i < plain:
                v = join(keep.v, swap.v)
            g = k @ q[i] / np.sqrt(q.shape[1])
            for h, t in enumerate(TIMES):
                peak = np.max(t * g)
                w = np.exp(t * g - peak)
                z = peak + np.log(np.mean(w))
                zdiff = max(zdiff, abs(z - known.z[h, j + 2, i]))
                if i < plain:
                    y = np.dot(w / w.sum(), v)
                    ydiff = max(ydiff, float(np.max(abs(y - known.y[h, j + 2, i]))))
    check(max(ydiff, zdiff) < 1.0e-8)
    return dict(literal_y=ydiff, literal_z=zdiff, literal_rows=len(rows))
