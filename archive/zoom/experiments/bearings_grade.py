"""Score immutable address lists and fixed contrasts within four complete titles."""

import csv
from collections import defaultdict

import numpy as np

from src.bearings import DIRECT
from src.bearings_bank import FOLDER
from src.data import RESULTS
from src.rays_data import VOLUMES

from .bearings_lists import validate_order
from .common import write
from .hop_eval import Evidence
from .volume_data import full, gold

FIELDS = (
    "first",
    "any3",
    "complete8",
    "fraction8",
    "complete32",
    "words3",
    "words8",
    "words32",
)
DRAWS = 20000
SEED = 41170


def direct_scores(chosen):
    return [
        (DIRECT, "pooled"),
        (chosen["native"], DIRECT),
        (chosen["tied"], chosen["expanded"]),
        (chosen["tied"], chosen["maximum"]),
    ]


def quality(meta, idx):
    validate_order(idx, meta.n, len(meta.lengths))
    out = meta.evaluate(idx.astype(int))
    return np.column_stack(
        (
            out[1]["any"],
            out[3]["any"],
            out[8]["complete"],
            out[8]["fraction"],
            out[32]["complete"],
            out[3]["words"],
            out[8]["words"],
            out[32]["words"],
        )
    )


def intervals(sizes, delta, draws=DRAWS, seed=SEED):
    """Reuse the same draw of complete requests in all paired comparisons."""
    sizes = np.asarray(sizes)
    if (
        sizes.ndim != 1
        or sizes.dtype.kind not in "ui"
        or not len(sizes)
        or sizes.min() < 1
        or delta.ndim != 2
        or sizes.sum() != len(delta)
        or not np.isfinite(delta).all()
        or delta.shape[1] < 1
        or draws < 1
    ):
        raise ValueError("Check within-title panels")
    rng = np.random.default_rng(seed)
    mean = np.empty((draws, delta.shape[1]))
    for start in range(0, draws, 250):
        sl = slice(start, min(start + 250, draws))
        pos = []
        offset = 0
        for n in sizes:
            pos.append(offset + rng.integers(n, size=(sl.stop - start, n)))
            offset += n
        mean[sl] = delta[np.concatenate(pos, axis=1)].mean(axis=1)
    alpha = 0.025 / delta.shape[1]
    return np.quantile(mean, (0.025, 0.975, alpha, 1 - alpha), axis=0).T


def contrast(choices, panel, sizes):
    rows, differences = [], []
    for left, right in direct_scores(choices):
        for label in ("any3", "complete8"):
            i = FIELDS.index(label)
            a, b = panel[left][:, i], panel[right][:, i]
            rows.append(
                dict(
                    method=left,
                    reference=right,
                    outcome=label,
                    n=len(a),
                    wins=int((a > b).sum()),
                    losses=int((a < b).sum()),
                    value=a.mean(),
                    alternative=b.mean(),
                    delta=(a - b).mean(),
                )
            )
            differences.append(a - b)
    ci = intervals(sizes, np.column_stack(differences))
    for row, (lo, hi, lower, upper) in zip(rows, ci, strict=True):
        row.update(
            lo=lo, hi=hi, lower=lower, upper=upper, correction=len(rows), draws=DRAWS, seed=SEED
        )
    return rows


def summary(book, panel, hops, choices):
    rows = []
    for name in sorted(panel):
        x = panel[name]
        for tag, mask in (("all", np.ones(len(hops), dtype=bool)), ("four", hops == 4)):
            if np.any(mask):
                rows.append(
                    dict(
                        book=book,
                        method=name,
                        subset=tag,
                        selected=" ".join(sorted(k for k, v in choices.items() if v == name)),
                        n=int(mask.sum()),
                        **dict(zip(FIELDS, x[mask].mean(axis=0), strict=True)),
                    )
                )
    return rows


def main():
    with (RESULTS / "bearings_pick.csv").open() as f:
        choices = {row["family"]: row["method"] for row in csv.DictReader(f)}
    data, rows, sizes, hops = defaultdict(list), [], [], []
    for book in VOLUMES:
        meta = Evidence(full(book), gold(book))
        if not (meta.strict.all() and meta.aligned.all()):
            raise ValueError("Unexpected missing address")
        with np.load(FOLDER / f"{book}-orders.npz") as f:
            if len(f.files) != 312 or (data and set(data) != set(f.files)):
                raise ValueError("Missing address panel")
            scores = {k: quality(meta, f[k]) for k in f.files}
        sizes.append(meta.n)
        hops.append(meta.hops)
        for k, v in scores.items():
            data[k].append(v)
        rows.extend(summary(book, scores, meta.hops, choices))
    all_rows = {k: np.concatenate(v) for k, v in data.items()}
    joined = np.concatenate(hops)
    if len(joined) != 406:
        raise ValueError("Inconsistent question count")
    rows.extend(summary("pooled", all_rows, joined, choices))
    write("bearings_quality", rows)
    comparisons = contrast(choices, all_rows, sizes)
    write("bearings_pairs", comparisons)
    for r in comparisons:
        print(r)
    panel = set(choices.values()) | {
        DIRECT,
        "pooled",
        "bm25",
        "old_dense",
        "old_late",
        "old_mixed",
        "old_local",
    }
    for k in sorted(panel):
        print(k, all_rows[k].mean(axis=0).round(5))


if __name__ == "__main__":
    main()
