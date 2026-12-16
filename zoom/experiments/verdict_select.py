"""Choose on 3,072 development questions only. Reproduce selections with fresh callbacks."""

import json
from time import perf_counter

import numpy as np

from src.beacon import require
from src.beacon_field import PRICES
from src.beacon_panel import development
from src.data import OUT
from src.opportunity_net import distribution
from src.trail import Access
from src.velocity_store import check_seals
from src.verdict import FAMILIES, GROUPS, PREMIUMS, READOUTS, depth, forecast, play
from src.verdict_grade import Answers, replay

from .beacon_select import frozen
from .common import write
from .value_read import PICK, models

PATH = OUT / "verdict-settings.json"
TAGS = ("target", "guard", "mean", "diagnostic")


def leaders(family, rows, full):
    eligible = [r for r in rows if r["worst"] >= -0.01]
    cheap = [r for r in rows if r["reads"] <= 1]
    sub = [r for r in rows if r["reads"] < 8]
    require(bool(sub), "No diagnostic")

    def work(r):
        return r["reads"], r["tokens"], -r["worst"], -r["f1"]

    def guard(r):
        return -r["worst"], -r["f1"], r["reads"], r["tokens"]

    def mean(r):
        return -r["f1"], -r["worst"], r["reads"], r["tokens"]

    for tag, group, order in zip(
        TAGS, [eligible, cheap, cheap, sub], [work, guard, mean, guard], strict=True
    ):
        if group:
            yield dict(tag=tag, met=1, fallback=0, **min(group, key=order))
        elif tag == "target":
            yield dict(tag=tag, met=0, fallback=1, family=family, u=0, v=0, step=0, fee=0.0, **full)
        else:
            yield dict(tag=tag, met=0, fallback=0, **min(rows, key=work))


def paths(y, law, est, raw, answers):
    by_key = {k: [] for k in FAMILIES}
    start = perf_counter()
    for m, p, single in GROUPS:
        keys = [
            key for key, (t, _, r, q) in FAMILIES.items() if (r, q, t == "one") == (m, p, single)
        ]
        for a, b in PREMIUMS:
            model = forecast(y, law, a, b, m, p, est.source)
            gate = Access(raw)
            journey = play(
                y,
                model,
                gate,
                "one" if single else "two",
                count=8,
                audit=any(FAMILIES[k][0] in ("upper", "permanent", "mid") for k in keys),
            )
            gate.match(journey.action)
            for k in keys:
                policy, rule, _, _ = FAMILIES[k]
                counts = depth(journey.price, policy)
                masks, code = replay(journey, counts, READOUTS.index(rule))
                metrics = answers.table(masks, code)
                for j, fee in enumerate(PRICES):
                    by_key[k].append(
                        dict(
                            family=k,
                            u=a,
                            v=b,
                            step=j,
                            fee=fee,
                            **{name: float(v[j]) for name, v in metrics.items()},
                        )
                    )
        print(m, p, single, len(keys), round(perf_counter() - start, 3), flush=True)
    return by_key


def main():
    check_seals(
        "VERDICT-PLAN", "VERDICT-SELECT-CODE", "BEACON-FIT", "VALUE_MODELS", "VALUE_SELECTION"
    )
    require(json.loads(PICK.read_text())["chosen"] == "8-4694", "Wrong forecast")
    values = development("check")
    y, raw = values[:2]
    book = Answers.make(*values)
    require(book.n == 3072, "Unexpected panel")
    law = distribution(models("8-4694"), y, 8).verify()
    est = frozen()(y)
    grid = paths(y, law, est, raw, book)
    rows = [v for items in grid.values() for v in items]
    require(len(rows) == len(FAMILIES) * len(PREMIUMS) * len(PRICES), "Missing prices")
    write("verdict_search", rows)
    full = {
        k: float(v[0])
        for k, v in book.table(
            np.full((1, book.n), 255, np.uint8), (2 * book.winner + 1)[None, :]
        ).items()
    }
    selected = []
    for family, items in grid.items():
        policy, rule, m, p = FAMILIES[family]
        for r in leaders(family, items, full):
            selected.append(r)
            gate = Access(raw)
            model = forecast(y, law, r["u"], r["v"], m, p, est.source)
            journey = play(y, model, gate, policy, r["fee"], count=8 if r["fallback"] else None)
            gate.match(journey.action)
            code = journey.choice("fixed" if r["fallback"] else rule)
            stats = book.table(journey.action.mask[None, :], code[None, :])
            for key, v in stats.items():
                require(abs(r[key] - v[0]) < 1e-12, "Policy failed replay " + family + " " + key)
            if r["tag"] == "target":
                print(
                    family,
                    r["met"],
                    r["u"],
                    r["v"],
                    r["step"],
                    round(r["reads"], 4),
                    round(r["worst"], 6),
                    flush=True,
                )
    write("verdict_selection", selected)
    PATH.write_text(json.dumps(selected, sort_keys=True, indent=2) + "\n")
    print("verified", len(rows), len(selected), flush=True)


if __name__ == "__main__":
    main()
