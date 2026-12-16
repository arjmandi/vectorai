"""What the second reader could see as the candidate budget grows."""

import numpy as np

from .shelves_grade import resamples, titles
from .vertex_score import indices

STORED = ("start", "direct", "gradient", "one", "incoming", "paid")
METHODS = (*STORED, "splice", "refill", "keep")
GROUPS = ("primary", "four")
CROSS = (
    ("gradient", "start"),
    ("gradient", "direct"),
    ("gradient", "incoming"),
    ("gradient", "refill"),
    ("incoming", "direct"),
    ("splice", "paid"),
    ("splice", "incoming"),
    ("gradient", "paid512"),
    ("incoming", "paid512"),
    ("splice", "paid512"),
)


def join(head, tail):
    """Consume the full prefix, then skip any repeats in the second list."""
    if (
        head.ndim != 2
        or tail.ndim != 2
        or len(head) != len(tail)
        or head.shape[1] > tail.shape[1]
        or not np.issubdtype(tail.dtype, np.integer)
        or not np.issubdtype(head.dtype, np.integer)
        or np.any(tail < 0)
        or np.any(head < -1)
    ):
        raise ValueError("Check ordered addresses")
    n = tail.shape[1]
    result = np.empty_like(tail)
    for k, (x, y) in enumerate(zip(head, tail, strict=True)):
        prefix = x[x >= 0]
        if len(np.unique(prefix)) != len(prefix) or len(np.unique(y)) != n:
            raise ValueError("Repeated address")
        result[k] = np.r_[prefix, y[~np.isin(y, prefix)]][:n]
    return result


def all_lists(t):
    x = {k: t[k + "_rank"] for k in STORED}
    x["splice"] = join(x["paid"][:, :64], x["incoming"])
    x["refill"] = join(t["filtered_rank"], x["direct"])
    x["keep"] = join(x["paid"][:, :64], x["start"])
    if not np.array_equal(x["splice"][:, :64], x["paid"][:, :64]) or not np.array_equal(
        np.sort(x["keep"], axis=1), np.sort(x["start"], axis=1)
    ):
        raise ArithmeticError("Lost paid locations")
    return x


def first(bits, need, locations):
    n, width = locations.shape
    if (
        n != len(bits)
        or np.any(locations < 0)
        or np.any(locations >= bits.shape[1])
        or not np.isin(need, range(1, 5)).all()
    ):
        raise ValueError("Incomplete proposals")
    hit = np.take_along_axis(bits, locations, axis=1)
    mask = 1 << np.arange(4)
    present = (hit[:, :, None] & mask[None, None, :]) != 0
    # A missing target sits just beyond the last priced opportunity.
    times = np.where(present.any(1), present.argmax(1) + 1, width + 1)
    return np.where(np.arange(4)[None, :] < need[:, None], times, 0).astype("i")


def panel(book, need, mask, visible, width):
    """One cumulative distribution of last arrivals, another for average coverage."""
    ix, sizes = indices(book, mask)
    u = visible[ix]
    depth = np.arange(1, width + 1)[None, :]
    if not np.array_equal((u > 0).sum(1), need[ix]):
        raise ArithmeticError("Missing or repeated source")
    end = np.max(u, axis=1)
    complete = depth >= end[:, None]
    count = sum((k[:, None] > 0) & (k[:, None] <= depth) for k in u.T)
    fraction = count / need[ix, None]
    return (titles(complete, sizes), titles(fraction, sizes), complete.sum(0), count.sum(0), sizes)


def earliest(v, threshold):
    ix = np.nonzero(v >= threshold - 1e-14)[0]
    return int(ix[0] + 1) if len(ix) else 0


def curve(name, subset, p, ref):
    x, y, a, b, sizes = p
    u, v = x.mean(0), y.mean(0)
    r, t = ref[0].mean(0)[-1], ref[1].mean(0)[-1]
    first_at, second_at = earliest(u, r), earliest(v, t)
    if np.any(np.diff(u) < -1e-13) or np.any(np.diff(v) < -1e-13):
        raise ArithmeticError("Nonmonotone prefix statistics")
    summary = dict(
        subset=subset,
        method=name,
        n=sum(sizes),
        works=len(sizes),
        width=len(a),
        target=r,
        first=first_at,
        fraction=t,
        first_fraction=second_at,
        complete_half=u[len(u) // 2 - 1],
        fraction_half=v[len(v) // 2 - 1],
        complete_end=u[-1],
        fraction_end=v[-1],
    )
    rows = [
        dict(
            subset=subset,
            method=name,
            depth=i + 1,
            n=sum(sizes),
            hits=a[i],
            found=b[i],
            complete=h,
            fraction=g,
        )
        for i, (h, g) in enumerate(zip(u, v, strict=True))
    ]
    return rows, summary


def bands(panels, reps=20000, block=128, seed=87491):
    # All operations use exactly the same sampled work order across the two populations.
    sizes = panels[GROUPS[0], "start"][-1]
    n = len(sizes)
    changes = []
    specs = []
    for group in GROUPS:
        for a, b in CROSS:
            x = panels[group, a][0]
            y = panels[group, b.removesuffix("512")][0]
            if y.shape != x.shape or len(x) != n:
                raise ValueError("Incompatible work samples")
            changes.append(x - (y[:, [-1]] if b == "paid512" else y))
            specs.append((group, a, b))
    # Do not materialize a matrix of all draws by all widths.
    mat = np.stack(changes, axis=1)
    d = mat.mean(0)
    centered = (mat - d).reshape(n, -1)
    freq = resamples(np.random.default_rng(seed), "title", sizes, reps)
    maximum = np.empty(reps)
    for i in range(0, reps, block):
        dev = freq[i : i + block] @ centered
        maximum[i : i + block] = np.max(abs(dev), axis=1)
    cut = np.quantile(maximum, 0.95)
    end = freq @ mat[:, :, -1]
    lo, hi = np.quantile(end, (0.025, 0.975), axis=0)
    rows = []
    for j, (group, a, b) in enumerate(specs):
        v = d[j]
        last = int(np.flatnonzero(v <= cut)[-1] + 1) if (v <= cut).any() else 0
        pos = np.flatnonzero(v > cut)
        rows.append(
            dict(
                subset=group,
                left=a,
                right=b,
                works=n,
                depths=len(v),
                curves=len(specs),
                reps=reps,
                radius=cut,
                half=v[len(v) // 2 - 1],
                end=v[-1],
                low95=lo[j],
                high95=hi[j],
                low=v[-1] - cut,
                high=v[-1] + cut,
                first=int(pos[0] + 1) if len(pos) else 0,
                sustained=(last + 1) if last < len(v) else 0,
                positive=len(pos),
            )
        )
    return rows
