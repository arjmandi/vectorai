"""Training-only interval targets, exact book exclusion and frozen projection maps."""

import numpy as np

from .guten import check
from .mimosa import HOME, KEEP

SCALES = (4, 16, 64)
PARTS = ("raw", "aligned")
DEPTHS = (6, 9, 12)
FEATURES = (
    "begin",
    "end",
    "inside",
    "position",
    *(f"{stem}_{k}" for stem in ("begin", "end") for k in SCALES),
    "present",
)
P = len(FEATURES)
RIDGE = 0.01
WIDTH = 384


def slices(data):
    key = np.r_[0, 1 + np.flatnonzero(np.diff(data.meta[:, 0])), len(data.meta)]
    check(len(key) == data.index.size + 1)
    ptr = data.words[key]
    start = data.meta[key[:-1], 3]
    check(np.array_equal(start + np.diff(ptr), data.meta[key[1:] - 1, 4]))
    return ptr, start


def response(n, intervals):
    """Coordinates here are within a single original paragraph."""
    z = np.zeros((n, P))
    if not intervals:
        return z
    x = np.arange(n)
    for a, b, w in intervals:
        check(0 <= a < b <= n and 0 < w <= 1)
        z[a, 0] += w
        z[b - 1, 1] += w
        z[a:b, 2] += w
        z[a:b, 3] += w * np.linspace(0, 1, b - a)
        j = 4
        for anchor in (a, b - 1):
            for scale in SCALES:
                z[:, j] += w * np.exp(-np.abs(x - anchor) / scale)
                j += 1
        z[:, -1] += w
    check(z.max() <= 1 + 1e-12 and z.min() >= 0 and np.isfinite(z).all())
    return z


def targets(data, raw, extra):
    ptr, start = slices(data)
    check(len(raw) == len(extra) == len(data.index) == 30)
    targets = np.zeros((len(data.positions), len(PARTS), P))
    stats = []
    ledger = []
    for h in range(2):
        hit = multiple = crossing = positive = words = individual = 0
        for i, (before, after) in enumerate(zip(raw, extra, strict=True)):
            check(not (before and after))
            group = before or (after if h else [])
            positive += int(bool(group))
            found = []
            for a, b, k in group:
                ranks = np.flatnonzero(data.index[i] == k)
                if len(ranks):
                    j = i * KEEP + int(ranks[0])
                    check(start[j] <= a < b <= start[j] + ptr[j + 1] - ptr[j])
                    found.append((j, int(a - start[j]), int(b - start[j])))
                    crossing += int(
                        np.any(
                            (data.meta[:, 0] == j) & (a < data.meta[:, 4]) & (data.meta[:, 4] < b)
                        )
                    )
            hit += int(bool(found))
            multiple += int(len(found) > 1)
            individual += len(found)
            for j in sorted({p[0] for p in found}):
                intervals = [(a, b, 1 / len(found)) for k, a, b in found if j == k]
                w = slice(ptr[j], ptr[j + 1])
                y = response(ptr[j + 1] - ptr[j], intervals)
                targets[w, h] = y
                words += int((y[:, 2] > 0).sum())
            ledger.extend((h, i, *entry) for entry in found)
        check(np.allclose(targets[:, h, :2].sum(0), hit))
        stats.append(
            dict(
                kind=PARTS[h],
                questions=30,
                positive=positive,
                found=hit,
                miss=positive - hit,
                multiple=multiple,
                occurrences=individual,
                across=crossing,
                words=words,
            )
        )
    check((targets[:, 0] <= targets[:, 1]).all())
    return targets.reshape(len(targets), -1), stats, np.asarray(ledger, "i").reshape(-1, 5)


def solve(moment, cross):
    """The final row and column of moment contain the unpenalized intercept."""
    n = moment[-1, -1]
    check(n > 0 and moment.ndim == cross.ndim == 2 and moment.shape == (len(cross),) * 2)
    check(np.allclose(moment, moment.T, rtol=0, atol=1e-8))
    mu = moment[:-1, -1] / n
    mean = cross[-1] / n
    cov = moment[:-1, :-1] / n - np.outer(mu, mu)
    rho = RIDGE * np.diag(cov).mean()
    check(rho > 0)
    a = cov + np.eye(len(mu)) * rho
    b = cross[:-1] / n - np.outer(mu, mean)
    beta = np.linalg.solve(a, b)
    err = np.max(abs(a @ beta - b))
    check(err < 1e-9 and np.isfinite(beta).all())
    return np.vstack([beta, mean - mu @ beta]), float(rho), float(err)


def combine(items, omit=None):
    """Never include the held book, even in a subtractive floating-point intermediate."""
    selected = [(a, b) for i, (a, b) in enumerate(items) if i != omit]
    check(bool(selected) and len(selected) == len(items) - int(omit is not None))
    moments, cross = map(sum, zip(*selected, strict=True))
    models = []
    rows = []
    for j in range(len(moments)):
        beta, rho, err = solve(moments[j], cross[j])
        models.append(beta)
        rows.append((moments[j, -1, -1], rho, err))
    return np.stack(models), rows


def label_file(book):
    return HOME / f"{int(book)}-targets.npz"


def stats_file(book):
    return HOME / f"{int(book)}-moments.npz"


def store_file(book):
    return HOME / f"{int(book)}-states.npy"


def beta_file():
    return HOME / "maps.npz"
