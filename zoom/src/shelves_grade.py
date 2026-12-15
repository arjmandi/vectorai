"""Paired uncertainty under two declared sampling units and an explicit price for misses."""

import numpy as np

DETAIL = ("gap", "max_abs", "same8", "norm_safe", "max_safe", "range_safe")
TASK = ("first", "any3", "complete8", "fraction8", "complete32", "words3", "words8", "words32")
NAMES = ("error", "overlap", *DETAIL, *TASK)
COMPARISONS = (
    ("field", "", "error"),
    ("field", "", "overlap"),
    *(("field", other, name) for other in ("maximum", "learned") for name in ("error", "overlap")),
    *(
        ("field", other, name)
        for other in ("reference", "trained")
        for name in ("any3", "complete8")
    ),
)
DRAWS = 20000
SEEDS = {"question": 42105, "title": 42106}


def estimates(x):
    if x.shape[-1] != len(NAMES) + 1:
        raise ValueError("Unexpected score fields")
    with np.errstate(divide="ignore", invalid="ignore"):
        err = np.sqrt(x[..., :1] / x[..., 1:2])
    return np.concatenate((err, x[..., 2:]), axis=-1)


def titles(data, sizes):
    if len(data) != sum(sizes) or not len(sizes) or min(sizes) < 1:
        raise ValueError("Check title partition")
    return np.stack([r.mean(axis=0) for r in np.split(data, np.cumsum(sizes)[:-1])])


def resamples(rng, unit, sizes, n):
    if unit == "title":
        m = len(sizes)
        draws = rng.integers(m, size=(n, m)) + m * np.arange(n)[:, None]
        return np.bincount(draws.ravel(), minlength=n * m).reshape(n, m) / m
    if unit != "question":
        raise ValueError("Unknown sampling unit")
    rows = []
    for m in sizes:
        draws = rng.integers(m, size=(n, m)) + m * np.arange(n)[:, None]
        rows.append(np.bincount(draws.ravel(), minlength=n * m).reshape(n, m))
    return np.hstack(rows) / sum(sizes)


def paired(panel, sizes, unit, draws=DRAWS):
    """Use only the sufficient statistics needed for the planned ten contrasts."""
    if unit not in SEEDS or draws < 1:
        raise ValueError("Check sampling plan")
    keys = sorted({key for left, right, _ in COMPARISONS for key in (left, right) if key})
    z = np.stack([panel[k] for k in keys], axis=1)
    if z.ndim != 3 or z.shape[2] != len(NAMES) + 1:
        raise ValueError("Wrong scores")
    # The reranker has no numerical approximation to the teacher.
    if unit == "title":
        z = titles(z, sizes)
    elif len(z) != sum(sizes) or min(sizes) <= 0:
        raise ValueError("Wrong counts")
    focus = set()
    for a, b, k in COMPARISONS:
        for reader in (a, b):
            if reader:
                for j in (0, 1) if k == "error" else (NAMES.index(k) + 1,):
                    focus.add((reader, j))
    fields = sorted(focus)
    x = np.stack([z[:, keys.index(k), j] for k, j in fields], axis=1)
    if not np.isfinite(x).all() or any(
        np.any(x[:, i] <= 0) for i, (_, j) in enumerate(fields) if j == 1
    ):
        raise ValueError("Invalid input to comparison")

    def read(matrix, reader, k):
        if not reader:
            return np.zeros(matrix.shape[:-1])
        if k == "error":
            return np.sqrt(
                matrix[..., fields.index((reader, 0))] / matrix[..., fields.index((reader, 1))]
            )
        return matrix[..., fields.index((reader, NAMES.index(k) + 1))]

    observed = x.mean(axis=0)
    rng = np.random.default_rng(SEEDS[unit])
    trial = np.empty((draws, len(COMPARISONS)))
    for a in range(0, draws, 128):
        part = slice(a, min(a + 128, draws))
        sample = resamples(rng, unit, sizes, part.stop - a) @ x
        for j, (left, right, k) in enumerate(COMPARISONS):
            trial[part, j] = read(sample, left, k) - read(sample, right, k)
    tail = 0.025 / len(COMPARISONS)
    intervals = np.quantile(trial, (0.025, 0.975, tail, 1 - tail), axis=0).T
    output = []
    for (a, b, k), (lo, hi, lower, upper) in zip(COMPARISONS, intervals, strict=True):
        base, comp = read(observed, a, k), read(observed, b, k)
        output.append(
            dict(
                unit=unit,
                method=a,
                control=b,
                metric=k,
                kind="difference" if b else "level",
                titles=len(sizes),
                requests=sum(sizes),
                value=float(base),
                alternative=float(comp) if b else "",
                estimate=float(base - comp),
                lo=lo,
                hi=hi,
                lower=lower,
                upper=upper,
                correction=len(COMPARISONS),
                draws=draws,
                seed=SEEDS[unit],
            )
        )
    return output


def report(scores, books, hops, strict, aligned):
    if not scores or not all(a.shape == books.shape for a in (hops, strict, aligned)):
        raise ValueError("Check request populations")
    entries = []
    for label, valid in (
        ("all", np.ones(len(books), dtype=bool)),
        ("strict", strict),
        ("aligned", aligned),
        ("four", hops == 4),
        ("strict_four", (hops == 4) & strict),
    ):
        subset = books[valid]
        ids, counts = np.unique(subset, return_counts=True)
        if not len(ids):
            continue
        if not np.array_equal(subset, np.repeat(ids, counts)):
            raise ValueError("Book order changed")
        for reader, z in sorted(scores.items()):
            values = z[valid]
            means = titles(values, counts)
            groups = [
                ("pooled", values.mean(axis=0), len(subset)),
                ("equal", means.mean(axis=0), len(subset)),
            ]
            groups.extend(zip(ids, means, counts, strict=True))
            for key, avg, n in groups:
                raw = estimates(avg)
                out = {
                    k: (float(v) if np.isfinite(v) else "") for k, v in zip(NAMES, raw, strict=True)
                }
                entries.append(
                    dict(
                        subset=label,
                        book=key,
                        reader=reader,
                        n=int(n),
                        titles=len(ids) if type(key) is str else 1,
                        **out,
                    )
                )
    return entries
