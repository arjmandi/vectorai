"""Post-result checks for duplicate editions, true gains and a cheaper question path."""

import numpy as np

from src.data import RESULTS
from src.shelves_grade import DRAWS, NAMES, paired, resamples, titles

from .common import write


def groups(data, edition):
    book = data["books"].copy()
    keep = np.ones(len(book), bool)
    if edition == "pooled_editions":
        book[book == 37] = 35
    elif edition in ("drop37", "aligned15"):
        keep &= book != 37
        if edition == "aligned15":
            keep &= data["aligned"]
    elif edition != "original":
        raise ValueError("Check edition handling")
    _, sizes = np.unique(book[keep], return_counts=True)
    order = np.flatnonzero(keep)[np.argsort(book[keep], kind="stable")]
    return {k: x[order] for k, x in data.items() if x.ndim == 2}, sizes.tolist()


def cheaper(panel, sizes, edition, unit):
    choices = ("static_field", "static_raw_tilt")
    keys = ("any3", "complete8")
    outputs = []
    for a in choices:
        for name in keys:
            i = NAMES.index(name) + 1
            base = panel["field"][:, i]
            simpler = panel[a][:, i]
            outputs.append((a, name, simpler, base))
    diffs = np.stack([a - b for _, _, a, b in outputs], axis=1)
    if unit == "title":
        diffs = titles(diffs, sizes)
    rng = np.random.default_rng(128706)
    buf = np.concatenate(
        [resamples(rng, unit, sizes, min(128, DRAWS - a)) @ diffs for a in range(0, DRAWS, 128)]
    )
    tail = 0.025 / len(outputs)
    intervals = np.quantile(buf, [tail, 1 - tail], axis=0).T
    return [
        dict(
            edition=edition,
            unit=unit,
            method=name,
            metric=metric,
            estimate=point,
            lower=lo,
            upper=hi,
            gains=int((a > b).sum()),
            losses=int((a < b).sum()),
        )
        for (name, metric, a, b), point, (lo, hi) in zip(
            outputs, diffs.mean(0), intervals, strict=True
        )
    ]


def main():
    with np.load(RESULTS / "shelves_panels.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    rows = []
    for a in ("reference", "trained", "late", "maximum", "static_field", "static_raw_tilt"):
        for metric in ("any3", "complete8", "complete32", "same8"):
            i = NAMES.index(metric) + 1
            left = data["field"][:, i]
            right = data[a][:, i]
            if not (np.isin(left, [0, 1]).all() and np.isin(right, [0, 1]).all()):
                raise ValueError("Expected binary outcome")
            rows.append(
                dict(
                    method="field",
                    control=a,
                    metric=metric,
                    n=len(left),
                    total=int(left.sum()),
                    comparison=int(right.sum()),
                    gains=int((left > right).sum()),
                    losses=int((left < right).sum()),
                )
            )
    records, alternatives = [], []
    for name in ("original", "pooled_editions", "drop37", "aligned15"):
        panel, sizes = groups(data, name)
        for unit in ("title", "question"):
            part = paired(panel, sizes, unit)
            records.extend(dict(edition=name, **r) for r in part)
            alternatives.extend(cheaper(panel, sizes, name, unit))
    write("shelves_flips", rows)
    write("shelves_sensitivity", records)
    write("shelves_static", alternatives)


if __name__ == "__main__":
    main()
