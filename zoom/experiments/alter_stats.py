"""Tie each change to its exact original question and keep all versions together in resampling."""

import numpy as np
import pandas as pd

from src.alter import FAMILIES, family, keys, records
from src.data import RESULTS
from src.two_scoring import components

from .common import write
from .two_stats import draw

SEED = 47256
MEASURES = (
    "em",
    "f1",
    "sp_em",
    "sp_f1",
    "evi_em",
    "joint_em",
    "joint_f1",
    "alias_em",
    "retain",
    "both",
    "stale",
)


def intervals(box, clusters, draws=5000, seed=SEED):
    grid = []
    specs = []
    for group in ("adver", *FAMILIES):
        for metric in MEASURES:
            if group == "adver" and metric in ("sp_em", "sp_f1", "evi_em", "joint_em", "joint_f1"):
                continue
            for name, other, base in (
                ("flow", "flow", "clean"),
                ("local", "local", "clean"),
                ("flow", "local", group),
            ):
                a = box[group][name + "_" + metric]
                b = box[base][other + "_" + metric]
                if a.shape != b.shape or a.ndim != 1 or len(a) != len(clusters):
                    raise ValueError("Check pairs")
                key = dict(
                    kind=group,
                    reader=name,
                    against=base,
                    other=other,
                    metric=metric,
                    primary=int(metric == "em" and base == "clean" and name == "flow"),
                    n=len(a),
                    observed=a.mean(),
                    reference=b.mean(),
                    delta=(a - b).mean(),
                )
                specs.append(key)
                grid.append(a - b)
    ids = np.unique(clusters, return_inverse=True)[1]
    units = int(ids.max()) + 1
    matrix = np.column_stack([np.bincount(ids)] + [np.bincount(ids, weights=x) for x in grid])
    replicates = np.vstack(list(draw(matrix, seed, draws)))
    for row, delta in zip(specs, replicates.T, strict=True):
        a, b, c, d = np.quantile(delta, [0.025, 0.975, 0.005, 0.995])
        row.update(
            low=a,
            high=b,
            adjusted_low=c,
            adjusted_high=d,
            draws=draws,
            groups=units,
            largest=int(matrix[:, 0].max()),
            seed=seed,
        )
    return specs


def combine():
    roster = keys("all")
    tables = {}
    for label in ("audit", "verified", "grade", "run"):
        frame = pd.concat(
            [pd.read_csv(RESULTS / f"alter_{name}_{label}.csv") for name in roster],
            ignore_index=True,
        )
        frame["kind"] = frame["panel"].map(family)
        tables[label] = frame
        frame.to_csv(RESULTS / f"alter_{label}.csv", index=False)
    score = tables["grade"]
    panels = score.groupby(["kind", "reader", "group"], as_index=False).mean(numeric_only=True)
    ref = panels[panels.kind == "clean"].set_index(["reader", "group"])
    stats = []
    for row in panels.itertuples():
        if (row.reader, row.group) not in ref.index:
            continue
        prev = ref.loc[row.reader, row.group]
        if row.n != prev.n:
            continue
        stats.append(
            dict(
                kind=row.kind,
                reader=row.reader,
                group=row.group,
                n=int(row.n),
                em=row.em,
                f1=row.f1,
                base_em=prev.em,
                base_f1=prev.f1,
                relative_em=1 - row.em / prev.em if prev.em > 0 else None,
                relative_f1=1 - row.f1 / prev.f1 if prev.f1 > 0 else None,
                lost=row.lost / prev.em if prev.em > 0 else None,
                gained=row.won,
                retain=row.retain,
                alias_em=row.alias_em,
                copy=row.copy_em,
                sp_em=row.sp_em,
                evi_em=row.evi_em,
                joint_em=row.joint_em,
            )
        )
    write("alter_delta", stats)
    df = panels.loc[panels["group"] == "all"]
    print(
        df[["kind", "reader", "em", "f1", "alias_em", "retain", "lost"]]
        .round(5)
        .to_string(index=False)
    )
    panels.to_csv(RESULTS / "alter_means.csv", index=False)
    members = components([x["supporting_facts"] for x in records("clean")])
    np.testing.assert_array_equal(members, pd.read_csv(RESULTS / "twowiki_apr_cases.csv").component)
    box = {}
    for group in ("clean", "adver", *FAMILIES):
        columns = {
            k + "_" + m: np.zeros(len(members), float) for k in ("flow", "local") for m in MEASURES
        }
        for name in keys(group):
            with np.load(RESULTS / f"alter_{name}_scores.npz") as f:
                for k, v in columns.items():
                    v += f[k] / len(keys(group))
        box[group] = columns
    effects = intervals(box, members)
    if sum(r["primary"] for r in effects) != 5:
        raise ArithmeticError("Check family size")
    write("alter_effects", effects)


if __name__ == "__main__":
    combine()
