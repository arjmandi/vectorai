"""Paired uncertainty with both editions of one narrative in the same cluster."""

import numpy as np

from .shelves_grade import NAMES, resamples, titles

CONTRASTS = (
    *(
        (name, "" if term != "complete8" else "reference", term)
        for name in ("field", "vq", "rate12")
        for term in ("error", "overlap", "complete8")
    ),
    *(
        ("field", other, term)
        for other in ("direct", "twice", "same_direct")
        for term in ("error", "overlap")
    ),
    ("field", "reference", "any3"),
    ("field", "trained", "complete8"),
    ("rate12", "rate12_direct", "overlap"),
)
SEED = {"question": 45070, "title": 45071}
DRAWS = 20000


def group(labels):
    return np.where(labels == 37, 35, labels)


def indices(labels, mask):
    if labels.ndim != 1 or labels.shape != mask.shape or not mask.any() or mask.dtype != np.bool_:
        raise ValueError("Check work membership")
    work = group(labels)
    subset = np.flatnonzero(mask)
    idx = subset[np.argsort(work[subset], kind="stable")]
    names, sizes = np.unique(work[idx], return_counts=True)
    if np.any(np.repeat(names, sizes) != work[idx]):
        raise ValueError("Reordered title")
    return idx, sizes.tolist()


def task_position(term):
    return 0 if term == "error" else NAMES.index(term) + 1


def select(panel, idx):
    wanted = {}
    for left, right, term in CONTRASTS:
        for reader in (left, right):
            if reader:
                for i in (0, 1) if term == "error" else (task_position(term),):
                    wanted[reader, i] = panel[reader][idx, i]
    x = np.stack(list(wanted.values()), axis=1)
    if not np.isfinite(x).all():
        raise ValueError("Invalid comparison")
    slots = {key: j for j, key in enumerate(wanted)}

    def read(data, reader, term):
        if not reader:
            return np.zeros(data.shape[:-1])
        if term == "error":
            a = data[..., slots[reader, 0]]
            b = data[..., slots[reader, 1]]
            if np.any(a < 0) or np.any(b <= 0):
                raise ValueError("Check centered energies")
            return np.sqrt(a / b)
        return data[..., slots[reader, task_position(term)]]

    return x, read


def paired(labels, panel, unit, drop=False, draws=DRAWS):
    if (
        unit not in SEED
        or draws < 1
        or len(CONTRASTS) != 18
        or not all(t.shape == (len(labels), len(NAMES) + 1) for t in panel.values())
    ):
        raise ValueError("Check interval contract")
    idx, sizes = indices(labels, labels != 37 if drop else np.ones(len(labels), bool))
    x, read = select(panel, idx)
    if unit == "title":
        x = titles(x, sizes)
    mean = x.mean(axis=0)
    rng = np.random.default_rng(SEED[unit])
    trial = np.empty((draws, len(CONTRASTS)))
    for start in range(0, draws, 128):
        m = min(128, draws - start)
        h = resamples(rng, unit, sizes, m) @ x
        for j, (reader, other, metric) in enumerate(CONTRASTS):
            trial[start : start + m, j] = read(h, reader, metric) - read(h, other, metric)
    tail = 0.025 / len(CONTRASTS)
    limits = np.quantile(trial, (0.025, 0.975, tail, 1 - tail), axis=0).T
    output = []
    for desc, ci in zip(CONTRASTS, limits, strict=True):
        reader, other, metric = desc
        left = read(mean, reader, metric)
        right = read(mean, other, metric)
        lo, hi, lower, upper = ci
        output.append(
            dict(
                subset="drop37" if drop else "all",
                unit="work" if unit == "title" else unit,
                works=len(sizes),
                requests=len(idx),
                reader=reader,
                control=other,
                metric=metric,
                value=float(left),
                baseline=float(right) if other else "",
                estimate=float(left - right),
                lo=lo,
                hi=hi,
                lower=lower,
                upper=upper,
            )
        )
    return output


def transitions(books, panel, hops, aligned):
    entries = []
    for subset, valid in (
        ("all", np.ones(len(books), bool)),
        ("drop37", books != 37),
        ("four", hops == 4),
        ("aligned", aligned),
    ):
        for name, z in sorted(panel.items()):
            for term in ("first", "any3", "complete8", "complete32", "same8"):
                j = task_position(term)
                x = z[valid, j]
                y = panel["reference"][valid, j]
                if not np.isin(x, [0, 1]).all() or not np.isin(y, [0, 1]).all():
                    raise ValueError("Nonbinary outcome")
                entries.append(
                    dict(
                        subset=subset,
                        reader=name,
                        metric=term,
                        n=len(x),
                        correct=int(x.sum()),
                        reference=int(y.sum()),
                        gained=int((x > y).sum()),
                        lost=int((x < y).sum()),
                        both=int((x * y).sum()),
                    )
                )
    return entries
