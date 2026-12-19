"""Reveal the annotation bits after checking every saved order and every possible branch."""

import sys

import numpy as np

from src.fragment_rank import marks
from src.rooted_law import CUTS
from src.rooted_score import Panel, annotations, compare, grades, means, paired, ratios
from src.vertex_data import TOTAL, titles

from .common import write
from .rooted_data import checks, read, tab
from .rooted_policy import AUTOMATIC, BIDS, SHARES, fraction, validate
from .rooted_select import losses, observed, params, reopen
from .volume_data import gold


def concatenate(items):
    return {k: np.concatenate([a[k] for a in items]) for k in items[0]}


def reveal(split):
    checks("GRADE", "POLICY", "VAL-LISTS" if split == "val" else "TEST-LISTS")
    pick = params()
    freeze = tab(f"rooted_{split}_lists")
    if (
        tuple(int(v["book"]) for v in freeze) != titles(split)
        or sum(int(v["n"]) for v in freeze) != TOTAL[split][0]
    ):
        raise ValueError("Check order panel")
    records = []
    for row in freeze:
        records.append(validate(read("list-" + row["book"], row["sha256"]), int(row["n"])))
    t = concatenate(records)
    parts = []
    probs = []
    for (x, d), order in zip(reopen(split), records, strict=True):
        if len(x.qs) != len(order["mass"]):
            raise ValueError("Misaligned lists")
        y = gold(x.book)
        panel = annotations(y, x.ids, x.cost, x.book)
        parts.append(vars(panel))
        keep, hit, counts = marks(y, x.ids)
        np.testing.assert_array_equal(np.flatnonzero(panel.valid), keep)
        np.testing.assert_array_equal(panel.support[keep] > 0, hit)
        raw = observed(x, d, keep, hit, counts)
        log = {k: values for (k, _, _), values in losses(raw, [(a, *v) for a, v in pick.items()])}
        probs.append(dict(counts=raw[-1], **log))
    return Panel(**concatenate(parts)), t, concatenate(probs)


def likelihood(panel, table):
    use = panel.valid
    book = panel.book[use]
    rows = []
    for name, sub in (("unique", np.ones(len(book), bool)), ("four", panel.need[use] == 4)):
        for method in ("start", "local", "pairs", "conditioned"):
            full = table["counts"] + table["mask"] + table[method]
            stats = means(
                book,
                sub,
                dict(counts=table["counts"], mask=table["mask"], tail=table[method], joint=full),
            )
            rows.append(dict(subset=name, method=method, **stats))
    contrasts = [("conditioned", "pairs"), ("pairs", "local"), ("conditioned", "start")]
    intervals = compare(book, np.ones(len(book), bool), table, contrasts, False)
    return rows, intervals


def capacity(panel):
    n, d = panel.support.shape
    out = []
    s = panel.metrics(np.tile(np.arange(d), (n, 1)), (d,))
    for name, use in panel.labels().items():
        if not np.any(use):
            continue
        out.append(
            dict(
                subset=name,
                depth=d,
                count=s["complete"][use, 0].sum(),
                **means(panel.book, use, {k: v[:, 0] for k, v in s.items()}),
            )
        )
    return out


def value(panel, t, results):
    info = []
    calibration = []
    cond = results["feedback"]
    blind = results["blind"]
    actual = panel.state()
    probability = t["mass"][np.arange(len(actual)), actual]
    for j, d in enumerate(CUTS[1:], 1):
        gap = cond["utility"][:, j] - blind["utility"][:, j]
        lower = t[f"lower_{d}"]
        upper = t[f"upper_{d}"]
        fields = {
            k: t[f"{k}_{d}"]
            for k in (
                "model_complete",
                "model_fraction",
                "best_complete",
                "best_fraction",
                "swap",
                "slots",
            )
        }
        for name, use in panel.labels().items():
            if not np.any(use):
                continue
            stats = means(
                panel.book,
                use,
                dict(
                    **fields,
                    lower=lower,
                    upper=upper,
                    width=upper - lower,
                    mask_right=t["mass"].argmax(1) == actual,
                    mask_log=-np.log(probability),
                    mask_best=t["mass"].max(1),
                    observed=gap,
                    complete=blind["complete"][:, j],
                    fraction=blind["fraction"][:, j],
                    given_complete=cond["complete"][:, j],
                    given_fraction=cond["fraction"][:, j],
                ),
            )
            info.append(
                dict(
                    subset=name,
                    depth=d,
                    **stats,
                    positive=(lower[use] > 1e-10).sum(),
                    balance=t[f"balance_{d}"][use].max(),
                )
            )
        order = np.argsort(upper, kind="stable")
        for i, rows in enumerate(np.array_split(order, 5)):
            summary = dict(
                depth=d,
                fifth=i + 1,
                n=len(rows),
                forecast=upper[rows].mean(),
                lower=lower[rows].mean(),
                gain=gap[rows].mean(),
                positive=(gap[rows] > 0).sum(),
                negative=(gap[rows] < 0).sum(),
                four=(panel.need[rows] == 4).sum(),
            )
            calibration.append(summary)
    return info, calibration


def bids(panel, t, data):
    out = []
    intervals = []
    for j, d in enumerate(CUTS[1:], 1):
        for share in SHARES:
            rewards = {}
            limit = None
            for field in (*BIDS, "random"):
                x = fraction(t, panel.book, share, field, d)
                bought = x.sum()
                if limit is None:
                    limit = bought
                if abs(bought - limit) > 1e-8:
                    raise ArithmeticError("Unequal numbers of interruptions")
                v = {}
                for k in ("complete", "fraction", "utility", "words"):
                    a = data["blind"][k][:, j]
                    b = data["feedback"][k][:, j]
                    v[k] = a * (1 - x) + b * x
                rewards[field] = v["utility"]
                for name in ("all", "four"):
                    sub = panel.labels()[name]
                    stats = means(panel.book, sub, v)
                    out.append(
                        dict(
                            depth=d,
                            share=share,
                            method=field,
                            subset=name,
                            **stats,
                            asks=3 * x[sub].sum(),
                            expected_count=v["complete"][sub].sum(),
                        )
                    )
            if d == 32 and share < 100:
                intervals.extend(
                    dict(share=share, **r)
                    for r in compare(
                        panel.book,
                        panel.labels()["all"],
                        rewards,
                        [
                            ("upper", "random"),
                            ("upper", "entropy"),
                            ("upper", "gap"),
                            ("upper", "lower"),
                        ],
                        False,
                    )
                )
    return out, intervals


def main(split):
    if split not in ("val", "test"):
        raise ValueError("Unknown group")
    panel, t, probs = reveal(split)
    results = grades(panel, t, AUTOMATIC)
    quality, works = ratios(panel, results)
    prob, uncertainty = likelihood(panel, probs)
    utility, calibration = value(panel, t, results)
    cost, prices = bids(panel, t, results)
    effect = paired(panel, results)
    tables = dict(
        quality=quality,
        works=works,
        paired=effect,
        probabilities=prob,
        likelihood_paired=uncertainty,
        capacity=capacity(panel),
        value=utility,
        calibration=calibration,
        bids=cost,
        price_paired=prices,
    )
    for k, v in tables.items():
        write(f"rooted_{split}_" + k, v)
    for v in effect:
        if v["primary"]:
            print(
                split,
                v["left"],
                v["right"],
                v["diff"],
                v["adjusted_low"],
                v["adjusted_high"],
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
