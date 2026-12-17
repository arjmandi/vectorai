"""Reference-free numerical descriptors for manuscript displays."""

import hashlib

import numpy as np
from scipy.special import softmax

from .hickory_loss import standard
from .orchid import ensure

ORDER = ("context", "preference", "attention", "tangent", "finite", "shuffled")
NO_SLOPE = ORDER[:3]
PHYSICAL = ORDER[3:5]
PIECES = (0, 3, 8, 12)


def preference(count, length, logits):
    """Describe the portion of a labelled sentence actually preserved in a view."""
    c = np.asarray(count, float)
    n = np.asarray(length, float)
    z = np.asarray(logits, float)
    ensure(
        c.ndim == 2
        and len(c)
        and c.shape[1] == len(n) > 0
        and n.ndim == 1
        and z.shape == (3, len(n))
    )
    ensure(((c >= 0) & (c <= n)).all() and (n > 0).all() and np.isfinite(z).all())
    f = c / n
    touched = c > 0
    entire = c == n
    total = c.sum(1)
    output = [
        total,
        touched.sum(1),
        entire.sum(1),
        f.sum(1),
        f.max(1),
        np.sum(f**2, axis=1),
        np.divide(total, touched @ n, out=np.zeros_like(total), where=touched.any(1)),
    ]
    probs = softmax(z, axis=1)
    groups = []
    for a, q in zip(z, probs, strict=True):
        j = int(q.argmax())
        row = [f[:, j], touched[:, j], entire[:, j]]
        for temp in (0.5, 1.0, 2.0):
            p = softmax(a / temp)
            visible = f * p
            row += [
                visible.sum(1),
                visible.max(1),
                touched @ p,
                entire @ p,
                np.sum(visible**2, axis=1),
                np.divide(c @ p, total, out=np.zeros_like(total), where=total > 0),
            ]
        groups.append(np.column_stack(row))
        output.extend(row)
        output.extend(
            [
                np.full(len(c), v)
                for v in (
                    a.mean(),
                    a.std(),
                    q.max(),
                    np.sum(q * q),
                    -q @ np.log(np.maximum(q, 1.0e-300)),
                )
            ]
        )
    for i, j in ((0, 1), (0, 2), (1, 2)):
        output.extend(
            (
                f @ np.minimum(probs[i], probs[j]),
                f @ np.abs(probs[i] - probs[j]),
                np.full(len(c), np.abs(probs[i] - probs[j]).sum()),
            )
        )
    active = np.column_stack(output)
    ensure(np.isfinite(active).all())
    return active, groups


def level_values(sizes, field, count, length, logits, salt):
    """Use only the numerical observations available to each comparison."""
    ensure(len(sizes) == 3 and min(sizes) > 0 and field.shape == (sum(sizes), 3, 4, 12))
    ensure(len(count) == sum(sizes) and np.isfinite(field).all())
    raw, task = preference(count, length, logits)
    result = []
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(("orchid/" + salt).encode()).digest()[:8], "big")
    )
    i = 0
    for level, size in enumerate(sizes):
        s = slice(i, i + size)
        x = field[s].astype(float)
        groups = [np.column_stack((raw[s], task[level][s]))]
        for lo, hi in zip(PIECES[:-1], PIECES[1:], strict=True):
            z = x[..., lo:hi]
            # Keep task identity and emphasize the intended purpose at the current width.
            own = z[:, level].reshape(size, -1)
            groups.append(np.column_stack((z.reshape(size, -1), own)))
        out = [np.column_stack((v, standard(v))).astype("f") for v in groups]
        ensure(all(np.isfinite(v).all() for v in out))
        result.append((*out, rng.permutation(size)))
        i += size
    return result


def stack(rows):
    """Join all manuscripts in the same level order as the HICKORY loss."""
    levels = [r[j] for j in range(3) for r in rows]
    sizes = [len(v[-1]) for v in levels]
    offsets = np.r_[0, np.cumsum(sizes)[:-1]]
    perm = np.concatenate([q[-1] + offset for q, offset in zip(levels, offsets, strict=True)])
    ensure(np.array_equal(np.sort(perm), np.arange(sum(sizes))))
    return (*[np.vstack([v[j] for v in levels]) for j in range(4)], perm)


def extend(base, extra, kind):
    ensure(kind in ORDER and len(extra) == 5 and all(len(a) == len(base) for a in extra))
    if kind == "context":
        return base
    order = ORDER.index(kind)
    blocks = [base, *extra[: min(order, 4)]]
    if kind == "shuffled":
        perm = extra[-1]
        blocks[3] = blocks[3][perm]
        blocks[4] = blocks[4][perm]
    return np.column_stack(blocks)
