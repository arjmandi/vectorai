"""Select temperatures and tariffs using only the eight development titles."""

import numpy as np

from src.role_features import KEYS
from src.role_grade import (
    PRIMARY,
    TEMPS,
    STRENGTH,
    PRICES,
    RULES,
    average,
    choose_laws,
    choose_price,
)
from src.role_math import weights
from src.role_policy import loss
from .common import write
from .role_panel import get, labels, law


def fit(data, meta):
    use = meta.unique
    multi = use & ((meta.visible >= 0).sum(1) >= 2)
    tab = []
    for t in TEMPS:
        for beta in STRENGTH:
            w = weights(data[PRIMARY], data["role_faces"], t, beta)
            nll = loss(w, meta.visible)
            row = dict(
                T=t,
                beta=beta,
                n=int(use.sum()),
                loss=average(nll, meta.title, use),
                multi=average(nll, meta.title, multi),
            )
            tab.append(row)
    winners = choose_laws(tab)
    report = []
    for name, pair in winners.items():
        p = law(data, pair, name)
        nll = loss(p.w, meta.visible)
        report.append(
            dict(
                law=name,
                T=pair[0],
                beta=pair[1],
                n=int(use.sum()),
                loss=average(nll, meta.title, use),
                multi=average(nll, meta.title, multi),
            )
        )
    return winners, tab, report


def price(p, meta, words, key, model, method, source):
    out = []
    use = meta.populations()["primary"]
    for fee in PRICES:
        bill = p.allocate(words, "single", method, fee)
        scores = meta.measure(bill, words, "single")
        value = {k: float(average(t[:, 0], meta.title, use)) for k, t in scores.items()}
        out.append(
            dict(
                method=key,
                law=model,
                rule=method,
                source=source,
                price=fee,
                reward=value["complete"] + 0.5 * value["fraction"],
                **value,
            )
        )
    return out


def main():
    data = get("val")
    meta = labels(data, "val")
    winners, table, selected = fit(data, meta)
    print("laws", winners, flush=True)
    words = data["words"]
    offers = []
    choices = []

    def record(rows):
        best = choose_price(rows)
        choices.append(best)
        offers.extend(rows)
        print(
            best["method"],
            best["price"],
            round(best["complete"], 5),
            round(best["fraction"], 5),
            flush=True,
        )

    for name, pair in winners.items():
        p = law(data, pair, name)
        if name == "roles":
            # Use these factors for forecast diagnostics only. Plain selection uses raw logits.
            original = p.raw
            for key in KEYS:
                p.raw = data[key]
                record(price(p, meta, words, key, name, "plain", key))
            p.raw = original
        for rule in RULES:
            record(price(p, meta, words, name + "_" + rule, name, rule, PRIMARY))
    if len(choices) != 26 or len(offers) != 26 * len(PRICES):
        raise ValueError("Incomplete proposals")
    for name, t in (("loss", table), ("laws", selected), ("prices", offers), ("choices", choices)):
        write("role_" + name, t)


if __name__ == "__main__":
    main()
