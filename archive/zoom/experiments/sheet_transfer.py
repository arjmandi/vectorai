"""Post-hoc sensitivity to the fraction of claims reusing marked evidence.

This module reads aggregate counts. No labels enter a policy or an ordering.
"""

import csv
import json
from pathlib import Path

import numpy as np

from src.sheet_grade import PANELS, ballots

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def partition(count, hits, focus="shared"):
    """Disjoint mentioned groups. A reused claim can have unique marks too."""
    hit = np.asarray(hits)
    size = np.asarray(count)
    if (
        hit.ndim != 4
        or hit.shape[2:] != (3, len(PANELS))
        or size.shape != (len(hit), len(PANELS))
        or not np.issubdtype(hit.dtype, np.integer)
        or not np.issubdtype(size.dtype, np.integer)
        or focus == "all"
    ):
        raise ValueError("Check input dimensions and group")
    i = PANELS.index(focus)
    n = np.stack([size[:, i], size[:, 0] - size[:, i]], axis=-1).astype(float)
    v = np.stack([hit[..., i], hit[..., 0] - hit[..., i]], axis=-1).astype(float)
    if not (np.all(v >= 0) and np.all(v <= n[:, None, None, :])):
        raise ValueError("Partition does not fit the counts")
    if not np.all(n.sum(0)):
        raise ValueError("Empty group")
    return n, v


def summary(n, v, compare, draws):
    a, b = compare
    # Appending aggregate cells here keeps the denominator visible.
    size = np.column_stack((n, n.sum(1)))
    achieved = np.concatenate((v, v.sum(-1, keepdims=True)), axis=-1)
    achieved = np.concatenate((achieved, achieved.mean(2, keepdims=True)), axis=2)
    first, second = achieved.sum(0)[[a, b]] / size.sum(0)
    d = achieved[:, a] - achieved[:, b]
    diff = first - second
    boot = np.asarray(draws) @ size
    valid = np.all(boot > 0, axis=1)
    if not valid.any():
        raise ValueError("No bootstrap with both groups")
    vals = (draws[valid] @ d.reshape(len(d), -1)).reshape(-1, 4, 3) / boot[valid, None, :]
    for i, cap in enumerate([112, 256, 512, "average"]):
        denominator = diff[i, 0] - diff[i, 1]
        crossover = -diff[i, 1] / denominator if denominator else np.nan
        for j, key in enumerate(("shared", "unique", "all")):
            lo, hi = np.quantile(vals[:, i, j], [0.025, 0.975])
            yield dict(
                cap=cap,
                group=key,
                n=round(size[:, j].sum()),
                first=first[i, j],
                control=second[i, j],
                difference=diff[i, j],
                lo=lo,
                hi=hi,
                draws=len(vals),
                crossover=crossover if 0 < crossover < 1 else "",
            )


def run():
    output = []
    for model in ("shared", "external", "lexical"):
        config = json.loads((ROOT / "output" / "sheet" / f"{model}.json").read_bytes())
        for part in ("dev", "test"):
            with np.load(OUT / f"sheet_marks_{model}_{part}.npz") as f:
                names = f["methods"].tolist()
                n, v = partition(f["count"], f["groups"])
            assert config["methods"] == names
            draws = ballots(len(n))
            choices = (config["direct"], "split_refill_reverse", "joint_off", "joint_low")
            for base in dict.fromkeys(choices):
                pair = names.index("joint"), names.index(base)
                for out in summary(n, v, pair, draws):
                    output.append(dict(model=model, split=part, base=base, **out))
    with (OUT / "sheet_transfer.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    run()
