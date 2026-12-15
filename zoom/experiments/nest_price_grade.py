"""Read stored schedules and recompute all annotations only after the cost run."""

import csv

import numpy as np

from src.clause_data import RESULTS, read
from src.sheet_grade import document, summarize

from .clause_calibrate import outfile
from .clause_grade import lock as verify_split
from .common import write
from .nest_price import CAPS, READERS, RUNS


def table(rows, model, method, field):
    return np.array([float(rows[model, i, method][field]) for i in range(123)])


def profile(rows, models, part, draw, inc):
    data = []
    fields = "time earlier sum split calls price cuts work done changed flips difference".split()

    def panel(method, field):
        return np.stack([table(rows, k, method, field) for k in models]) * inc

    def sampled(method, field):
        return draw @ panel(method, field).sum(0)

    for method in RUNS:

        def peak(x, method=method):
            return panel(method, x).max()

        def ratio(x, method=method):
            top = sampled("original", x)
            bottom = sampled(method, x)
            if np.any(bottom <= 0):
                raise ArithmeticError("Empty denominator")
            low, high = np.quantile(top / bottom, [0.025, 0.975])
            return {
                f"{x}_ratio": panel("original", x).sum() / panel(method, x).sum(),
                f"{x}_lo": low,
                f"{x}_hi": high,
            }

        data.append(
            dict(
                group=part,
                method=method,
                n=inc.sum(),
                **{x: panel(method, x).sum() for x in fields},
                **{
                    x: peak(x)
                    for x in ("peak", "reverse", "together", "price_peak", "drift", "gap")
                },
                **ratio("time"),
                **ratio("sum"),
            )
        )
    return data


def main():
    with open(RESULTS / "nest_price.csv") as f:
        rows = {(v["model"], int(v["doc"]), v["method"]): v for v in csv.DictReader(f)}
    with np.load(RESULTS / "nest_price.npz") as f:
        if f["methods"].tolist() != list(RUNS):
            raise ValueError("Check run order")
        plans = {m: f[m] for m in READERS}
    draws = np.random.default_rng(433).multinomial(123, np.full(123, 1 / 123), size=5000)
    cost = []
    for group in ("all", "other", *READERS):
        models = READERS if group in ("all", "other") else (group,)
        inc = np.ones((len(models), 123), bool)
        if group == "other":
            inc[0, 82] = False
        cost += profile(rows, models, group, draws, inc)
    write("nest_price_cost", cost)
    verify_split("check")
    book = read("test")
    ref = book.marks(release=True)
    stats = []
    outputs = []
    for m in READERS:
        with np.load(outfile(m, "test")) as f:
            sign = f["guess"]
        documents = [
            document(
                plans[m][:, :, r],
                ref.marked[r],
                ref.tag[i],
                sign[i],
                book.words[r],
                book.cues[r],
                CAPS,
            )
            for i, r in enumerate(book.rows)
        ]
        entries, _, raw = summarize(documents, list(RUNS), ["nested"] * len(RUNS), CAPS)
        with open(RESULTS / f"nest_score_{m}_test.csv") as f:
            old = {
                v["cap"]: float(v["signed"]) for v in csv.DictReader(f) if v["method"] == "coupled"
            }
        for r in entries:
            if r["method"] == "original" and abs(r["signed"] - old[str(r["cap"])]) > 1e-10:
                raise ArithmeticError("Mismatch in original result")
            stats.append(dict(model=m, **r))
        amount = raw["marks"]
        for u, method in enumerate(RUNS):
            for i in range(123):
                delta = amount[i, u] - amount[i, 0]
                outputs.append(
                    dict(
                        model=m,
                        doc=i,
                        method=method,
                        truth=raw["count"][i, 0],
                        change=delta[:, 0].sum(),
                        complete=delta[:, 1].sum(),
                        count=amount[i, u, :, 0].sum(),
                        **{f"delta_{cap}": x for cap, x in zip(CAPS, delta[:, 0], strict=True)},
                    )
                )
    write("nest_price_grade", stats)
    write("nest_price_marks", outputs)
    for g in cost[:8]:
        print(
            g["group"],
            g["method"],
            g["n"],
            g["done"],
            g["changed"],
            g["peak"],
            g["time"],
            g["time_ratio"],
            g["sum_ratio"],
        )
    print("Different grades", sum(r["change"] != 0 for r in outputs))


if __name__ == "__main__":
    main()
