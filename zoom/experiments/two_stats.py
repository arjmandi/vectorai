"""Nine confirmatory contrasts on April and separate December sensitivity results."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.two_oracle import frontier, policy_rows

from .common import write


def criterion(release):
    triplets = [
        ("learned", "prior", "em"),
        ("learned", "plain", "em"),
        ("learned", "linear", "em"),
        ("joint", "full", "em"),
        ("joint", "none", "em"),
        ("joint", "fixed", "em"),
        ("joint", "risk", "em"),
        ("joint", "margin", "em"),
        ("joint", "full", "f1"),
        ("joint", "gain", "em"),
        ("joint", "whole", "em"),
        ("joint_low", "full", "em"),
        ("joint_low", "fixed", "em"),
        ("joint_low", "margin_low", "em"),
        ("joint_low", "risk_low", "em"),
        ("learned", "prior", "title"),
        ("learned", "initial", "em"),
        ("learned", "first", "em"),
        ("learned", "graph", "em"),
        ("learned", "plain", "f1"),
        ("learned", "lookup", "em"),
        ("learned", "fast", "em"),
    ]
    n_primary = 9 if release == "apr" else 0
    return triplets, n_primary


def population(release):
    f = RESULTS / f"twowiki_{release}_metrics.npz"
    with np.load(f) as z:
        records = {k: z[k] for k in z.files}
    cases = pd.read_csv(RESULTS / f"twowiki_{release}_cases.csv")
    if len(cases) != len(records["score/learned/em"]):
        raise ValueError("Different sample sizes")
    return cases, records


def tags(cases):
    label = [
        ("all", np.ones(len(cases), bool)),
        ("available", cases.feasible == 1),
        ("unavailable", cases.feasible == 0),
        ("same_question", cases.in_training > 0),
        ("new_question", cases.in_training == 0),
        ("same_in_eval", cases.repeated > 1),
        ("no_role", cases.history == 0),
        ("some_roles", (cases.history > 0) & (cases.history < cases.title_n)),
        ("all_roles", cases.history == cases.title_n),
        ("unseen_articles", cases.any_article == 0),
        ("two_titles", cases.four == 0),
        ("four_titles", cases.four == 1),
        ("first_only", cases["first"] == 1),
        ("needs_later", cases["first"] == 0),
        ("duplicate", cases.duplicate > 0),
        ("case_collision", cases.case_collision > 0),
    ]
    for name, mask in label:
        yield name, np.array(mask, bool)


def subgroup(cases, records):
    out = []
    for name, mask in tags(cases):
        for name2 in (
            "learned",
            "prior",
            "plain",
            "first",
            "linear",
            "full",
            "joint",
            "none",
            "risk",
            "margin",
        ):
            row = dict(group=name, method=name2, n=mask.sum())
            for metric in ("em", "f1", "title", "count", "words"):
                v = records[f"score/{name2}/{metric}"][mask]
                row[metric] = v.mean() if len(v) else ""
            for metric in ("feasible", "ceiling", "addresses"):
                v = cases[metric][mask]
                row[metric] = v.mean() if len(v) else ""
            out.append(row)
    return out


def draw(matrix, seed, n=5000, batch=128):
    """Ordinary bootstrap with replacement. Rows contain sums in each sampling unit."""
    rng = np.random.default_rng(seed)
    size = len(matrix)
    for start in range(0, n, batch):
        count = min(batch, n - start)
        ids = rng.integers(size, size=(count, size))
        weights = np.zeros((count, size))
        for i, index in enumerate(ids):
            weights[i] = np.bincount(index, minlength=size)
        result = weights @ matrix
        yield result[:, 1:] / result[:, :1]


def estimate(cases, records, release):
    terms, confirm = criterion(release)
    n = len(cases)
    values = []
    budgets = []
    laws = []
    for method, ref, metric in terms:
        a = records[f"score/{method}/{metric}"]
        if ref != "fixed":
            values.append(a - records[f"score/{ref}/{metric}"])
        else:
            laws.append(len(values))
            values.append(a)
            budgets.append(records[f"work/{method}/reviewed"])
    cost, em = policy_rows(records["budget/k"], records["budget/lines"], records["budget/scores"])
    matrix = np.column_stack((np.ones(n), *values, *budgets, cost, em))
    m, b = len(terms), len(laws)

    def decode(table):
        start = table[:, :m].copy()
        budget = table[:, m : m + b]
        prices = table[:, m + b : m + b + 64]
        utility = table[:, -64:]
        for j, k in enumerate(laws):
            start[:, k] -= frontier(prices, utility, budget[:, j])
        return start

    point = decode(matrix[:, 1:].mean(0, keepdims=True))[0]
    frontier_rows = []
    for j, k in enumerate(laws):
        method = terms[k][0]
        goal = budgets[j].sum()
        prices = cost.sum(0, keepdims=True)
        quality = em.mean(0, keepdims=True)
        top, a, z, prob = frontier(prices, quality, [goal], True)
        frontier_rows.append(
            dict(
                method=method,
                n=n,
                budget=goal,
                left=a[0],
                right=z[0],
                weight=prob[0],
                lower=prices[0, a[0]],
                higher=prices[0, z[0]],
                mix=top[0],
                measured=values[k].mean(),
                delta=point[k],
            )
        )
    effects = []
    for group in ("component", "question"):
        unit = cases.component if group == "component" else np.arange(n)
        _, number, sizes = np.unique(unit, return_inverse=True, return_counts=True)
        grouped = np.zeros((len(sizes), matrix.shape[1]))
        np.add.at(grouped, number, matrix)
        sample = np.vstack(
            [decode(block) for block in draw(grouped, 590001 if group == "component" else 95812)]
        )
        for k, (a, c, f) in enumerate(terms):
            primary = k < confirm
            alpha = 0.025 / (confirm if primary else 1)
            lo, hi, low, high = np.quantile(sample[:, k], [0.025, 0.975, alpha, 1 - alpha])
            result, baseline = records[f"score/{a}/{f}"].mean(), None
            if c != "fixed":
                target = records[f"score/{c}/{f}"]
                baseline = target.mean()
                diff = records[f"score/{a}/{f}"] - target
                helped, hurt = (diff > 0).sum(), (diff < 0).sum()
            else:
                baseline = result - point[k]
                helped = hurt = ""
            effects.append(
                dict(
                    group=group,
                    n=n,
                    groups=len(sizes),
                    largest=sizes.max(),
                    singletons=(sizes == 1).sum(),
                    samples=len(sample),
                    primary=primary,
                    method=a,
                    control=c,
                    metric=f,
                    result=result,
                    base=baseline,
                    delta=point[k],
                    low=low,
                    high=high,
                    nominal_low=lo,
                    nominal_high=hi,
                    helped=helped,
                    hurt=hurt,
                )
            )
    return effects, frontier_rows


def main(release):
    cases, records = population(release)
    write(f"twowiki_{release}_subgroups", subgroup(cases, records))
    effects, mix = estimate(cases, records, release)
    write(f"twowiki_{release}_effects", effects)
    write(f"twowiki_{release}_fixed", mix)
    print(release, "done")
    print(
        pd.DataFrame(effects)
        .head(9)[["method", "control", "metric", "delta", "low", "high", "helped", "hurt"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    for ver in sys.argv[1:]:
        main(ver)
