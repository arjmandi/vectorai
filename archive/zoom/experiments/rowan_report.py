"""Reproduce the saliency comparisons from article-level totals."""

import csv
import io
import sys
from itertools import product

import numpy as np

from src.data import RESULTS
from src.rowan import LEVELS, METHODS, SOFT, check
from src.velocity_store import check_seals

GROUPS = ("source", "rival")
DRAWS = 10000


def records(phase):
    with (RESULTS / f"rowan_tune_{phase}.csv").open() as f:
        rows = list(csv.DictReader(f))
    levels = LEVELS if phase == "hard" else SOFT
    titles = sorted({int(r["article"]) for r in rows})
    variables = list(rows[0])[4:]
    x = {k: np.full((len(METHODS), len(levels), len(titles), 2), np.nan) for k in variables}
    for r in rows:
        key = (
            METHODS.index(r["method"]),
            levels.index(float(r["resolution"])),
            titles.index(int(r["article"])),
            GROUPS.index(r["role"]),
        )
        for k in variables:
            check(np.isnan(x[k][key]))
            x[k][key] = float(r[k])
    n = x["pairs"]
    check(
        all(np.isfinite(v).all() for v in x.values())
        and np.all(n > 0)
        and np.all(n == n[0, 0, :, 0, None])
        and n[0, 0].sum() == 2048
    )
    if phase == "hard":
        check(
            np.array_equal(x["same"] + x["context"], x["possible"])
            and np.array_equal(n, x["possible"] + x["lost"])
            and np.all(x["physical"] <= n)
            and np.all(x["tokens"] <= x["original"])
            and np.all(x["tokens"] == x["tokens"][0])
            and (np.diff(x["possible"], axis=1) >= 0).all()
        )
    return x, titles


def summarize(x, phase):
    levels = LEVELS if phase == "hard" else SOFT
    for i, j, group in product(range(len(METHODS)), range(len(levels)), (*GROUPS, "both")):
        sel = slice(None) if group == "both" else GROUPS.index(group)
        totals = {
            k: (v[i, j, :, sel].max() if k == "max_difference" else v[i, j, :, sel].sum())
            for k, v in x.items()
        }
        n = int(totals["pairs"])
        row = dict(role=group, method=METHODS[i], resolution=levels[j], n=n)
        if phase == "hard":
            row.update(
                **{
                    k: int(totals[k])
                    for k in (
                        "same",
                        "possible",
                        "lost",
                        "context",
                        "first",
                        "last",
                        "physical",
                        "tokens",
                        "original",
                    )
                }
            )
            row.update(
                rate=row["same"] / n,
                ceiling=row["possible"] / n,
                conditional=row["same"] / max(1, row["possible"]),
                maximum=totals["max_difference"],
                **{k: totals[k] / n for k in ("pool", "visible", "restricted", "signed")},
            )
        else:
            t = totals
            cov = t["joint"] - t["observed"] * t["forecast"] / n
            den = (t["actual2"] - t["observed"] ** 2 / n) * (
                t["forecast2"] - t["forecast"] ** 2 / n
            )
            row.update(
                **{k: t[k] / n for k in ("observed", "forecast", "absolute", "error", "positive")},
                correlation=cov / np.sqrt(max(1.0e-30, den)),
                rmse=np.sqrt(t["error2"] / n),
                rms_zero=np.sqrt(t["actual2"] / n),
            )
        yield row


def intervals(x, seed=220168, draws=DRAWS):
    n = x["pairs"].shape[2]
    rng = np.random.default_rng(seed)
    count = rng.multinomial(n, [1 / n] * n, size=draws).astype(float)
    names = (
        ("plus_effect", "plus_attention"),
        ("plus_effect", "answer"),
        ("effect", "attention"),
        ("plus_effect", "window"),
    )
    for j, group, (lead, other) in product(range(len(LEVELS)), (*GROUPS, "both"), names):
        sel = (
            slice(None) if group == "both" else slice(GROUPS.index(group), GROUPS.index(group) + 1)
        )
        a, b = METHODS.index(lead), METHODS.index(other)
        size = x["pairs"][a, j, :, sel].sum(-1)
        normal = count @ size
        for metric in ("same", "possible", "context", "pool", "visible"):
            p = x[metric][a, j, :, sel].sum(-1)
            q = x[metric][b, j, :, sel].sum(-1)
            scale = 100 if metric in ("same", "possible", "context") else 1
            delta = scale * (p - q)
            low, high = np.quantile((count @ delta) / normal, [0.025, 0.975])
            yield dict(
                primary=int(
                    group == "both" and metric == "same" and j == 1 and other == "plus_attention"
                ),
                role=group,
                method=lead,
                control=other,
                resolution=LEVELS[j],
                metric=metric,
                pairs=int(size.sum()),
                articles=n,
                change=delta.sum() / size.sum(),
                low=low,
                high=high,
            )


def save(name, items, verify):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(items[0]))
    writer.writeheader()
    writer.writerows(items)
    file = RESULTS / f"rowan_{name}.csv"
    if verify or file.exists():
        check(file.read_bytes() == f.getvalue().encode())
    else:
        file.write_bytes(f.getvalue().encode())


def main(verify):
    check_seals("ROWAN-PLAN", "ROWAN-CORE", "ROWAN-LIMITS", "ROWAN-REPORT-CODE")
    hard, titles = records("hard")
    soft, other = records("soft")
    check(titles == other and np.array_equal(hard["pairs"], soft["pairs"]))
    save("agreement", list(summarize(hard, "hard")), verify)
    save("calibration", list(summarize(soft, "soft")), verify)
    tests = list(intervals(hard))
    check(sum(v["primary"] for v in tests) == 1)
    save("differences", tests, verify)
    print(next(r for r in tests if r["primary"]))


if __name__ == "__main__":
    main({"export": False, "verify": True}[sys.argv[1]])
