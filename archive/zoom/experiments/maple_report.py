"""Public numerical checks for the reader-independent forecast plus endpoint agreement."""

import csv
import io
import sys
from itertools import product

import numpy as np

from src.data import RESULTS
from src.maple_data import NAMES
from src.maple_eval import ALL
from src.rowan import LEVELS, check
from src.velocity_store import check_seals

GROUPS = ("source", "rival")
DRAWS = 10000


def collect(phase):
    names = ALL if phase == "reader" else NAMES
    levels = LEVELS if phase == "reader" else (0.5,)
    with (RESULTS / f"maple_check_{phase}.csv").open() as f:
        rows = list(csv.DictReader(f))
    titles = sorted({int(r["article"]) for r in rows})
    x = {k: np.full((len(names), len(levels), len(titles), 2), np.nan) for k in list(rows[0])[4:]}
    for r in rows:
        key = (
            names.index(r["method"]),
            levels.index(float(r["resolution"])),
            titles.index(int(r["article"])),
            GROUPS.index(r["role"]),
        )
        for k in x:
            check(np.isnan(x[k][key]))
            x[k][key] = float(r[k])
    n = x["pairs"]
    check(
        all(np.isfinite(v).all() for v in x.values())
        and (n > 0).all()
        and (n == n[0, 0, :, 0, None]).all()
        and n[0, 0].sum() == 2048
    )
    if phase == "reader":
        check(
            (x["same"] + x["context"] == x["possible"]).all()
            and (n == x["possible"] + x["lost"]).all()
            and (x["tokens"] == x["tokens"][0]).all()
            and (x["tokens"] <= x["original"]).all()
            and (np.diff(x["possible"], axis=1) >= 0).all()
        )
    else:
        check(np.all(x["best"] >= x["recovered"] - 1.0e-6) and (x["divergence"] >= -1.0e-5).all())
    return x, names, levels, titles


def report(data):
    x, names, levels, _ = data
    for i, j, group in product(range(len(names)), range(len(levels)), (*GROUPS, "both")):
        sel = slice(None) if group == "both" else GROUPS.index(group)
        total = {k: v[i, j, :, sel].sum() for k, v in x.items()}
        n = int(total.pop("pairs"))
        row = dict(role=group, method=names[i], resolution=levels[j], n=n)
        if "same" in x:
            yield dict(
                **row,
                **{k: int(v) for k, v in total.items()},
                rate=total["same"] / n,
                ceiling=total["possible"] / n,
                conditional=total["same"] / max(1, total["possible"]),
            )
        else:
            yield dict(**row, **{k: v / n for k, v in total.items()})


def differences(data, seed=220170, draws=DRAWS):
    x, names, levels, titles = data
    rng = np.random.default_rng(seed)
    n = len(titles)
    w = rng.multinomial(n, [1 / n] * n, size=draws).astype(float)
    baselines = (
        "plus_attention",
        "answer",
        "effect",
        "teacher_plus_effect",
        "teacher_answer",
        "teacher_window",
        "teacher_random",
    )
    for j, group, other in product(range(len(levels)), (*GROUPS, "both"), baselines):
        sel = (
            slice(None) if group == "both" else slice(GROUPS.index(group), GROUPS.index(group) + 1)
        )
        size = x["pairs"][0, j, :, sel].sum(-1)
        denom = w @ size
        for metric in ("same", "possible", "context"):
            a = x[metric][names.index("plus_effect"), j, :, sel].sum(-1)
            b = x[metric][names.index(other), j, :, sel].sum(-1)
            delta = 100 * (a - b)
            lo, hi = np.quantile((w @ delta) / denom, [0.025, 0.975])
            yield dict(
                primary=int(
                    other == "plus_attention" and group == "both" and j == 1 and metric == "same"
                ),
                method="plus_effect",
                control=other,
                role=group,
                resolution=levels[j],
                metric=metric,
                n=int(size.sum()),
                articles=n,
                change=delta.sum() / size.sum(),
                low=lo,
                high=hi,
            )


def save(name, rows, verify):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    file = RESULTS / f"maple_{name}.csv"
    if verify or file.exists():
        check(file.read_bytes() == f.getvalue().encode())
    else:
        file.write_bytes(f.getvalue().encode())


def main(verify):
    check_seals("MAPLE-PLAN", "MAPLE-REPORT-CODE", "MAPLE-GRADES", "MAPLE-OFFERS")
    a = collect("reader")
    b = collect("field")
    check(a[-1] == b[-1] and np.array_equal(a[0]["pairs"][0, 0], b[0]["pairs"][0, 0]))
    save("agreement", list(report(a)), verify)
    save("accuracy", list(report(b)), verify)
    diffs = list(differences(a))
    check(sum(v["primary"] for v in diffs) == 1)
    save("differences", diffs, verify)
    print(next(r for r in diffs if r["primary"]))


if __name__ == "__main__":
    main({"export": False, "verify": True}[sys.argv[1]])
