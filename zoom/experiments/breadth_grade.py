"""Explore intermediate widths of the previously evaluated rankings."""

from collections import defaultdict

import numpy as np

from src.breadth import GROUPS, METHODS, STORED, all_lists, bands, curve, first, panel
from src.edge_data import digest
from src.reciprocal_grade import Labels, populations
from src.reciprocal_view import COUNTS
from src.vertex_score import group
from src.vertex_study import verify

from .common import write
from .reciprocal_display import check, saved
from .rooted_data import files, load, tab
from .volume_data import gold


def gather():
    for k in ("BREADTH-PLAN", "BREADTH-CODE", "RECIPROCAL-DISPLAY", "RECIPROCAL-RESULTS"):
        verify(k + ".sha256")
    columns = defaultdict(list)
    for (b, item), row in zip(files("test").items(), tab("reciprocal_display"), strict=True):
        if b != int(row["book"]) or digest(saved(b)) != row["sha256"]:
            raise ValueError("Check prior order")
        with np.load(saved(b)) as pages:
            t = {k: pages[k] for k in pages.files}
        x = load(b, item)
        check(t, np.array([len(p.split()) for p in x.docs]))
        orders = all_lists(t)
        labels = Labels.from_edition(x, gold(b))
        if (np.bitwise_count(labels.support) > 1).any():
            raise ArithmeticError("This shortcut needs one reference per physical position")
        for a, v in labels.verify_sets().items():
            columns[a].append(v)
        for k, pos in orders.items():
            columns["rank_" + k].append(first(labels.support, labels.need, pos))
    return {k: np.concatenate(v) for k, v in columns.items()}


def parity(v):
    ref = {
        (q["subset"], q["method"], int(q["budget"])): q
        for q in tab("reciprocal_scores")
        if q["subset"] in GROUPS and q["method"] in STORED and q["view"] == "rank"
    }
    count = 0
    for row in v:
        t = row["subset"], row["method"], row["depth"]
        if t in ref:
            a = ref[t]
            if any(int(a[k]) != row[k] for k in ("hits", "n")) or any(
                abs(row[k] - float(a[k])) > 1e-12 for k in ("complete", "fraction")
            ):
                raise ArithmeticError("Different fixed-depth grade")
            count += 1
    if count != len(GROUPS) * len(STORED) * len(COUNTS):
        raise ArithmeticError("Missing comparisons")
    return count


def main():
    data = gather()
    labels = populations(data)
    scores = {}
    table = []
    ranges = []
    oracle = []
    shared = None
    for name in GROUPS:
        keep = labels[name]
        ref = np.unique(group(data["book"][keep]))
        if len(ref) != 19 or shared is not None and not np.array_equal(ref, shared):
            raise ArithmeticError("Unpaired works")
        shared = ref
        for model in METHODS:
            z = data["rank_" + model]
            scores[name, model] = panel(data["book"], data["needed"], keep, z, 512)
            # Sort just the marked sources that are present to obtain the perfect reorder bound.
            outside = z == 513
            pos = np.where((z > 0) & ~outside, 1, 0).cumsum(1)
            early = np.where(z > 0, np.where(outside, 513, pos), 0)
            a, b, u, v, _ = panel(data["book"], data["needed"], keep, early, 4)
            for i in range(4):
                oracle.append(
                    dict(
                        subset=name,
                        method=model,
                        depth=i + 1,
                        hits=u[i],
                        found=v[i],
                        complete=a[:, i].mean(),
                        fraction=b[:, i].mean(),
                    )
                )
        for model in METHODS:
            rows, summary = curve(model, name, scores[name, model], scores[name, "paid"])
            table.extend(rows)
            ranges.append(summary)
    tests = parity(table)
    print("comparisons", tests, "points", len(table), flush=True)
    intervals = bands(scores)
    write("breadth_curves", table)
    write("breadth_depths", ranges)
    write("breadth_bounds", oracle)
    write("breadth_bands", intervals)


if __name__ == "__main__":
    main()
