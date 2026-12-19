"""Nested distractors for a passage intervention, with no correct answers in this module."""

import numpy as np

from .scope_pair import PASSAGES, TIMES, check

SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, PASSAGES)
PAIRS = ((0, 0), (1, 1), (0, 1), (1, 0))
SEED = 681389


def menus(n=PASSAGES, seed=SEED):
    """The first address is privileged. Other passages have a common random priority."""
    p = np.random.default_rng(seed).permutation(n)
    group = np.arange(n)
    available = p[None, :] != group[:, None]
    x = np.column_stack((group, np.broadcast_to(p, (n, n))[available].reshape(n, n - 1)))
    check((np.sort(x, axis=1) == group).all() and np.array_equal(x[:, 0], group))
    for j in group:
        check(np.array_equal(x[j, 1:], p[p != j]))
    return x


def sizes(ptr, order, levels=SIZES):
    numbers = [np.diff(t) for t in ptr]
    n = len(order)
    check(len(numbers) == 2 and all(len(v) == n and (v > 0).all() for v in numbers))
    check(levels[0] == 1 and levels[-1] == n and (np.diff(levels) > 0).all())
    take = np.array(levels) - 1
    rest = []
    for v in numbers:
        counts = v[order].copy()
        counts[:, 0] = 0
        rest.append(np.cumsum(counts, axis=1)[:, take])
    words = np.stack([rest[left] + numbers[right][:, None] for left, right in PAIRS])
    check(words.shape == (4, n, len(levels)))
    for i, (background, focal) in enumerate(PAIRS):
        check(
            np.array_equal(
                words[i, :, -1], ptr[background][-1] - numbers[background] + numbers[focal]
            )
        )
    return words


def positions(ptr, owners):
    check(len(ptr) == 4 * len(owners) + 1 and ptr[0] == 0 and (np.diff(ptr) > 0).all())
    return np.repeat(np.repeat(owners, 4), np.diff(ptr))


def growing(q, keys, ptr, owners, order, lengths, levels=SIZES, batch=40):
    """Positive sums for every size. Use a shared max before transferring the focal term."""
    check(len(q) == len(owners) and len(keys) == 2 and len(ptr) == 2)
    check(all(k.dtype == np.float64 and len(k) == p[-1] for k, p in zip(keys, ptr, strict=True)))
    z = np.empty((len(levels), len(TIMES), 4, len(q)))
    scale = 1.0 / np.sqrt(q.shape[1])
    take = np.asarray(levels) - 1
    for a in range(0, len(q), batch):
        w = slice(a, a + batch)
        ids = owners[w]
        j = order[ids]
        x = [q[w] @ k.T for k in keys]
        high = np.maximum(x[0].max(axis=1), x[1].max(axis=1))
        for v in x:
            v -= high[:, None]
            v *= scale
            np.exp(v, out=v)
        for t, rate in enumerate(TIMES):
            base, focus = [], []
            for v, p in zip(x, ptr, strict=True):
                if rate == 2:
                    np.square(v, out=v)
                raw = np.add.reduceat(v, p[:-1], axis=1)
                ordered = np.take_along_axis(raw, j, axis=1)
                focus.append(ordered[:, :1].copy())
                ordered[:, 0] = 0
                base.append(np.cumsum(ordered, axis=1)[:, take])
                del raw, ordered
            for i, (background, focal) in enumerate(PAIRS):
                v0 = base[background] + focus[focal]
                check((v0 > 0).all())
                z[:, t, i, w] = (np.log(v0 / lengths[i, ids]) + high[:, None] * (scale * rate)).T
        del v, x
    check(np.isfinite(z).all())
    return z


def alone(q, keys, ptr, owners):
    """A second calculation. Evaluate individual sources in batches of their own queries."""
    score = np.empty((len(TIMES), 2, len(q)))
    count = 0
    for source in np.unique(owners):
        which = np.flatnonzero(owners == source)
        count += len(which)
        for side in range(2):
            s = slice(*ptr[side][source : source + 2])
            raw = keys[side][s] @ q[which].T / np.sqrt(q.shape[1])
            for t, rate in enumerate(TIMES):
                score[t, side, which] = np.logaddexp.reduce(raw * rate, axis=0) - np.log(len(raw))
    check(count == len(owners) and np.isfinite(score).all())
    return score


def prompt_means(z, ptr):
    n = (len(ptr) - 1) // 4
    check(len(ptr) == 4 * n + 1 and z.shape[-1] == ptr[-1])
    x = np.add.reduceat(z, ptr[:-1], axis=-1) / np.diff(ptr)
    return x.reshape(*x.shape[:-1], n, 4)


def literal(q, keys, ptr, owners, order, z, rows, levels=SIZES):
    """Rebuild each selected collection as a longer key matrix, including swapped worlds."""
    gap = 0.0
    check(min(rows) >= 0 and max(rows) < len(q))
    for u in rows:
        a = owners[u]
        for j, n in enumerate(levels):
            all_indices = order[a, :n]
            for w, (background, focal) in enumerate(PAIRS):
                seq = [
                    keys[side][slice(*ptr[side][k : k + 2])]
                    for pos, k in enumerate(all_indices)
                    for side in [background if pos else focal]
                ]
                raw = np.concatenate(seq, axis=0) @ q[u] / np.sqrt(q.shape[1])
                for i, t in enumerate(TIMES):
                    v = raw * t
                    value = v.max() + np.log(np.mean(np.exp(v - v.max())))
                    gap = max(gap, abs(z[j, i, w, u] - value))
    check(gap < 1e-8, gap)
    return float(gap)


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    check((norm > 1e-9).all())
    return x / norm


def cosine(q, hidden, ptr, owners, order, lengths, levels=SIZES):
    """Aggregate by passage in permutation order and take maxima over the same addresses."""
    n = len(owners)
    check(len(q) == 4 * n and len(hidden) == 2 and all(x.shape[0] == len(order) for x in hidden))
    total = [v * np.diff(p)[:, None] for v, p in zip(hidden, ptr, strict=True)]
    q1 = unit(q)
    d = [q1 @ unit(v).T for v in hidden]
    result = np.empty((2, len(levels), 4, len(q)))
    take = np.array(levels) - 1
    for s in np.unique(owners):
        ii = (np.flatnonzero(owners == s)[:, None] * 4 + np.arange(4)).ravel()
        outside = []
        best = []
        for sums, values in zip(total, d, strict=True):
            vec = sums[order[s]]
            vec[0] = 0.0
            outside.append(np.cumsum(vec, axis=0)[take])
            m = values[ii[:, None], order[s][None, :]]
            m[:, 0] = -np.inf
            best.append(np.maximum.accumulate(m, axis=1)[:, take])
        for w, (background, focal) in enumerate(PAIRS):
            mu = (outside[background] + total[focal][s]) / lengths[w, s, :, None]
            result[0, :, w, ii] = q1[ii] @ unit(mu).T
            result[1, :, w, ii] = np.maximum(best[background], d[focal][ii, s, None])
    check(np.isfinite(result).all() and np.max(np.abs(result[0, 0] - result[1, 0])) < 1e-10)
    return result.reshape(2, len(levels), 4, n, 4)


def cosine_check(q, hidden, ptr, owners, order, levels=SIZES):
    """Independent literal calculation for every group, level, prompt and orientation."""
    check(len(q) == 4 * len(owners))
    z = np.empty((2, len(levels), 4, len(q)))
    sizes = [np.diff(v) for v in ptr]
    for s in np.unique(owners):
        ii = (np.nonzero(owners == s)[0][:, None] * 4 + np.arange(4)).ravel()
        raw = q[ii]
        a = np.linalg.norm(raw, axis=1)[:, None]
        for j, n in enumerate(levels):
            rest = order[s, 1:n]
            for w, (background, focal) in enumerate(PAIRS):
                items = np.vstack((hidden[background][rest], hidden[focal][s]))
                counts = np.r_[sizes[background][rest], sizes[focal][s]]
                center = np.average(items, axis=0, weights=counts)
                x = items @ raw.T
                sim = x / (np.linalg.norm(items, axis=1)[:, None] * a.T)
                z[0, j, w, ii] = (raw @ center) / (a[:, 0] * np.linalg.norm(center))
                z[1, j, w, ii] = np.max(sim, axis=0)
    check(np.isfinite(z).all())
    return z.reshape(2, len(levels), 4, len(owners), 4)
