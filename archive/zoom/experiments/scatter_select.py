"""Choose two interpretations and three static controls using development only."""

from collections import defaultdict
from dataclasses import asdict

import numpy as np

from src.influence_grade import grade
from src.race_review import NAMES
from src.role_grade import PRIMARY
from src.scatter_fit import (
    Distribution,
    Ledger,
    all_points,
    correction,
    estimate,
    initial,
    probabilities,
)
from src.scatter_policy import (
    ALLOWANCE,
    BASIC,
    BLOCK,
    CHARGES,
    GAINS,
    Rule,
    allocate,
    begin,
    choose,
    forecast,
    pick,
    prefix,
)
from src.vertex_study import verify

from .common import write
from .race_panel import display
from .role_panel import get, labels
from .scatter_fit import restore
from .scatter_panel import panels


def readings(data, z, price, models):
    response, post = models
    s = data[PRIMARY]
    ledger = Ledger(z)
    x, fixed, known = begin(data, price, ledger)
    mass = probabilities(response, x)
    mask = prefix(s, 64)
    ledger.pay(mask & ~fixed)
    opened, y = ledger.record()
    np.testing.assert_array_equal(opened, mask)
    for name in NAMES:
        change = correction(post["continuous"], x[mask], y, name)
        delta = all_points(post["bins"], x, fixed, known, name)
        for gain in GAINS:
            real = s.astype("d", copy=True)
            real[mask] = estimate(s[mask], change, gain)
            yield "continuous", name, gain, real, None
            dist = Distribution.from_scores(s, mass, delta, gain)
            yield "bins", name, gain, dist.logits(mask, y), dist


def row(rule, scores, w, hit, count, valid):
    show = display(rule.menu(scores, w), w, "single")
    items = grade(show, w, hit, count, "single")
    return np.array(
        [items[k][valid, 0].mean() for k in ("complete", "fraction", "any", "items", "words")]
    )


def finalize(marks):
    if len(marks) != 8:
        raise ValueError("Check number of books")
    v = dict(
        zip(("complete", "fraction", "any", "items", "words"), np.mean(marks, axis=0), strict=True)
    )
    return dict(**v, reward=v["complete"] + 0.5 * v["fraction"])


def select(values):
    rows = []
    for rule, marks in values.items():
        rows.append(dict(**asdict(rule), **finalize(marks)))
    selected = pick(rows)
    write("scatter_grid", rows)
    write("scatter_interpret", selected)
    return {t["kind"]: Rule.from_row(t) for t in selected}


def split(dist, j):
    return Distribution(dist.rho[j], dist.paid[j], dist.mean[j])


def simulate(method, depth, data, z, price, dist):
    s, words = data[PRIMARY], data["words"]
    spent = np.zeros_like(s, bool)
    scores = np.empty_like(s, "d")
    for start in range(0, len(z), BLOCK):
        j = slice(start, start + BLOCK)
        group = split(dist, j)
        ledger = Ledger(z[j])
        ledger.pay(initial(s[j]))
        allocate(method, depth, s[j], words[j], price[j], group, ledger)
        mask, y = ledger.record()
        scores[j] = group.logits(mask, y)
        spent[j] = mask
    return scores, spent


def main():
    for item in (
        "SCATTER-FIT",
        "SCATTER-LEARN",
        "SCATTER-MODELS",
        "SCATTER-POLICY",
        "SCATTER-SELECT",
    ):
        verify(item + ".sha256")
    data = get("val")
    reference = labels(data, "val")
    masks = reference.populations()["primary"]
    books = {}
    scores = defaultdict(list)
    for b, x, z, price in panels("val"):
        m = data["title"] == b
        np.testing.assert_array_equal(data["ids"][m], x["ids"])
        part = (x["words"], reference.hits[m], reference.count[m], masks[m])
        models = restore(b % 4)
        books[b] = (x, z, price, part)
        for kind, name, gain, a, _ in readings(x, z, price, models):
            for fee in CHARGES:
                rule = Rule(kind, name, gain, fee)
                scores[rule].append(row(rule, a, *part))
        print("interpretation", b, len(scores), flush=True)
    rule = select(scores)["bins"]
    print("choice", rule, flush=True)
    grades = defaultdict(list)
    bills = defaultdict(list)
    for b, (x, z, price, part) in books.items():
        models = restore(b % 4)
        ledger = Ledger(z)
        dist = forecast(*begin(x, price, ledger), models, rule, x[PRIMARY])
        for method in BASIC:
            for depth in ALLOWANCE:
                a, paid = simulate(method, depth, x, z, price, dist)
                grades[(method, depth)].append(row(rule, a, *part))
                bills[(method, depth)].append((int(price[paid].sum()), len(a), int(paid.sum())))
        print("purchases", b, len(grades), flush=True)
    records = []
    for (name, depth), marks in grades.items():
        tokens, n, checks = np.sum(bills[(name, depth)], axis=0)
        records.append(
            dict(
                method=name,
                depth=depth,
                tokens=tokens / n,
                checks=checks / n,
                n=n,
                **finalize(marks),
            )
        )
    selected = choose(records)
    write("scatter_prices", records)
    write("scatter_selected", selected)
    for t in selected:
        print(t["depth"], t["method"], t["tokens"], t["complete"], flush=True)


if __name__ == "__main__":
    main()
